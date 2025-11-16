
import asyncio
import random
import time
import statistics
from collections import defaultdict, deque

# ---------------------- CONFIG ----------------------
CONFIG = {
    "num_clients": 10,
    "num_servers": 2,
    "sim_seconds": 30,
    "arrival_rate_per_client": 1.0,
    "mean_service_time": 0.5,
    "server_capacity": 5,

    # Load balancer
    "load_balancer": True,
    "lb_strategy": "least_connections",  # round_robin, least_connections, weighted

    # Autoscaling
    "autoscale": True,
    "scale_check_interval": 3,          # seconds
    "scale_up_threshold": 0.80,
    "scale_down_threshold": 0.20,
    "max_servers": 10,
    "min_servers": 1,
}
# ----------------------------------------------------

class Request:
    def __init__(self, client_id, created_at):
        self.client_id = client_id
        self.created_at = created_at
        self.started_at = None
        self.ended_at = None

class Server:
    def __init__(self, server_id, mean_service_time, capacity=None):
        self.server_id = server_id
        self.mean_service_time = mean_service_time
        self.capacity = capacity
        self.queue = deque()
        self.processing = 0
        self.handled = 0
        self.latencies = []
        self.dropped = 0
        self.lock = asyncio.Lock()
        self.running = False
        self._task = None

    def queue_length(self):
        return len(self.queue) + self.processing

    def can_accept(self):
        return True if self.capacity is None else self.queue_length() < self.capacity

    async def start(self):
        self.running = True
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        # signal stop and wait for task to finish (graceful: process remaining queue)
        self.running = False
        if self._task:
            await self._task

    async def _run(self):
        while self.running or self.queue:
            if not self.queue:
                await asyncio.sleep(0.01)
                continue
            req = self.queue.popleft()
            self.processing += 1
            req.started_at = time.time()
            service_time = random.expovariate(1.0 / self.mean_service_time)
            await asyncio.sleep(service_time)
            req.ended_at = time.time()
            self.latencies.append(req.ended_at - req.created_at)
            self.handled += 1
            self.processing -= 1

    async def accept_request(self, req):
        async with self.lock:
            if not self.can_accept():
                self.dropped += 1
                return False
            self.queue.append(req)
            return True

class LoadBalancer:
    def __init__(self, servers, strategy='round_robin', weights=None):
        self.servers = servers
        self.strategy = strategy
        self.weights = weights or [1] * len(servers)
        self._rr_index = 0

    async def dispatch(self, req):
        if not self.servers:
            return False, None

        if self.strategy == 'round_robin':
            s = self.servers[self._rr_index % len(self.servers)]
            self._rr_index += 1
            ok = await s.accept_request(req)
            return ok, s.server_id if ok else None

        if self.strategy == 'least_connections':
            s = min(self.servers, key=lambda srv: srv.queue_length())
            ok = await s.accept_request(req)
            return ok, s.server_id if ok else None

        if self.strategy == 'weighted':
            total = sum(self.weights)
            pick = random.uniform(0, total)
            running = 0
            for s, w in zip(self.servers, self.weights):
                running += w
                if pick <= running:
                    ok = await s.accept_request(req)
                    return ok, s.server_id if ok else None

        s = random.choice(self.servers)
        ok = await s.accept_request(req)
        return ok, s.server_id if ok else None

async def client_behavior(client_id, duration, arrival_rate, dispatcher, stats):
    end = time.time() + duration
    while time.time() < end:
        await asyncio.sleep(random.expovariate(arrival_rate))
        req = Request(client_id, time.time())
        accepted, server_id = await dispatcher(req)
        stats['sent'] += 1
        if accepted:
            stats['accepted'] += 1
            stats['by_server'][server_id] += 1
        else:
            stats['dropped'] += 1

async def direct_dispatcher_factory(servers):
    # direct policy: choose a server with a bias (simulate naive client-side hashing or poor DNS)
    weights = [random.uniform(0.1, 1.5) for _ in servers]
    cumulative = []
    ssum = 0
    for w in weights:
        ssum += w
        cumulative.append(ssum)

    async def dispatch(req):
        pick = random.uniform(0, cumulative[-1])
        idx = 0
        while pick > cumulative[idx]:
            idx += 1
        server = servers[idx]
        ok = await server.accept_request(req)
        return ok, server.server_id if ok else None

    return dispatch

async def autoscaler(config, servers, lb, stop_event):
    # stop_event is an asyncio.Event used to request autoscaler shutdown
    while not stop_event.is_set():
        await asyncio.sleep(config['scale_check_interval'])

        # compute average queue length (queued + processing) across servers
        if not servers:
            continue
        loads = [s.queue_length() for s in servers]
        avg_load = sum(loads) / max(len(servers), 1)

        cap = config.get('server_capacity') if config.get('server_capacity') is not None else 10
        # avoid divide by zero
        cap = cap if cap > 0 else 10
        load_ratio = avg_load / cap

        # Scale UP
        if load_ratio > config['scale_up_threshold'] and len(servers) < config['max_servers']:
            new_id = max([s.server_id for s in servers]) + 1 if servers else 0
            new_s = Server(new_id, config['mean_service_time'], config['server_capacity'])
            await new_s.start()
            servers.append(new_s)
            if lb:
                lb.servers = servers
            print(f"[AUTOSCALE] Added server {new_id} (avg_queue={avg_load:.2f}, ratio={load_ratio:.2f})")

        # Scale DOWN
        elif load_ratio < config['scale_down_threshold'] and len(servers) > config['min_servers']:
            # remove the last server (simple strategy)
            removed = servers.pop()
            await removed.stop()
            if lb:
                lb.servers = servers
            print(f"[AUTOSCALE] Removed server {removed.server_id} (avg_queue={avg_load:.2f}, ratio={load_ratio:.2f})")

async def run_simulation(config):
    # Create initial servers
    servers = [Server(i, config['mean_service_time'], config['server_capacity']) for i in range(config['num_servers'])]
    for s in servers:
        await s.start()

    # Setup load balancer / dispatcher
    lb = LoadBalancer(servers, strategy=config['lb_strategy']) if config['load_balancer'] else None

    if config['load_balancer']:
        async def dispatcher(req):
            return await lb.dispatch(req)
    else:
        dispatcher = await direct_dispatcher_factory(servers)

    # Stats
    stats = {"sent": 0, "accepted": 0, "dropped": 0, "by_server": defaultdict(int)}

    # Launch clients
    client_tasks = [
        asyncio.create_task(client_behavior(cid, config['sim_seconds'], config['arrival_rate_per_client'], dispatcher, stats))
        for cid in range(config['num_clients'])
    ]

    # Launch autoscaler if requested (only when using a load balancer)
    autoscaler_task = None
    autoscale_stop = None
    if config.get('autoscale') and config.get('load_balancer'):
        autoscale_stop = asyncio.Event()
        autoscaler_task = asyncio.create_task(autoscaler(config, servers, lb, autoscale_stop))

    # Wait for clients to finish
    await asyncio.gather(*client_tasks)

    # Stop autoscaler nicely
    if autoscaler_task:
        autoscale_stop.set()
        # give it a moment to exit its loop and perform final actions
        await asyncio.sleep(0.1)
        if not autoscaler_task.done():
            autoscaler_task.cancel()
            try:
                await autoscaler_task
            except asyncio.CancelledError:
                pass

    # Stop all servers (they will finish their queues first)
    for s in list(servers):
        await s.stop()

    # Gather server stats
    summary = {
        "total_sent": stats['sent'],
        "total_accepted": stats['accepted'],
        "total_dropped": stats['dropped'],
        "per_server": []
    }

    for s in servers:
        avg_lat = statistics.mean(s.latencies) if s.latencies else 0
        summary['per_server'].append({
            "server_id": s.server_id,
            "handled": s.handled,
            "dropped": s.dropped,
            "avg_latency": avg_lat,
            "queue_seen": s.queue_length(),
        })

    return summary

def pretty_print_summary(summary, config):
    print("\n--- SIMULATION SUMMARY ---")
    print(f"Mode: {'Load Balancer (' + config['lb_strategy'] + ')' if config['load_balancer'] else 'Direct (no LB)'}")
    print(f"Duration: {config['sim_seconds']}s | Clients: {config['num_clients']} | Servers (initial): {config['num_servers']}")
    print(f"Total sent: {summary['total_sent']} | Accepted: {summary['total_accepted']} | Dropped: {summary['total_dropped']}")
    print("Per server:")
    for ps in summary['per_server']:
        print(f"  Server {ps['server_id']}: handled={ps['handled']}, dropped={ps['dropped']}, avg_latency={ps['avg_latency']:.3f}s")

if __name__ == '__main__':
    # Example runs: run both modes back-to-back to compare
    cfg = CONFIG.copy()
    print("Running simulation WITHOUT load balancer...")
    cfg['load_balancer'] = False
    cfg['autoscale'] = False
    summary_direct = asyncio.run(run_simulation(cfg))
    pretty_print_summary(summary_direct, cfg)

    print("\nRunning simulation WITH load balancer (round_robin)...")
    cfg2 = CONFIG.copy()
    cfg2['load_balancer'] = True
    cfg2['lb_strategy'] = 'round_robin'
    cfg2['autoscale'] = True
    summary_lb_rr = asyncio.run(run_simulation(cfg2))
    pretty_print_summary(summary_lb_rr, cfg2)

    print("\nRunning simulation WITH load balancer (least_connections)...")
    cfg3 = CONFIG.copy()
    cfg3['load_balancer'] = True
    cfg3['lb_strategy'] = 'least_connections'
    cfg3['autoscale'] = True
    summary_lb_lc = asyncio.run(run_simulation(cfg3))
    pretty_print_summary(summary_lb_lc, cfg3)

    print('\nDone.')
