"""
Load Balancer Simulator

This single-file Python simulator demonstrates network traffic from multiple client nodes to
multiple backend servers in two modes:
  1) Direct (no load balancer) - each client sends requests directly to a server chosen by
     a simple (possibly imbalanced) policy.
  2) With load balancer - clients send to a LoadBalancer which distributes requests using
     strategies such as round-robin, least-connections, or weighted round-robin.

Features:
- Asynchronous request generation and processing (asyncio)
- Poisson arrivals (exponential inter-arrival times) and exponential service times
- Collects stats: requests per server, average latency, queue lengths, dropped requests
- Simple configurable parameters (number of clients, servers, rates, strategy)

How to run:
    python simulator_load_balancer.py

You can modify the CONFIG dict at the top of the file to change simulation parameters.

"""

import asyncio
import random
import time
import statistics
from collections import defaultdict, deque

# ---------------------- CONFIG ----------------------
CONFIG = {
    "num_clients": 10,
    "num_servers": 4,
    "sim_seconds": 30,
    "arrival_rate_per_client": 1.0,  # mean requests per second per client
    "mean_service_time": 0.5,  # seconds
    "server_capacity": 5,  # queue capacity, None for infinite
    "drop_if_full": False,
    "load_balancer": True,
    "lb_strategy": "round_robin",  # options: round_robin, least_connections, weighted
    "server_weights": None,  # used if weighted is chosen, list of len num_servers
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
        self._task = None
        self.running = False

    def queue_length(self):
        return len(self.queue) + self.processing

    def can_accept(self):
        if self.capacity is None:
            return True
        return self.queue_length() < self.capacity

    async def start(self):
        self.running = True
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        self.running = False
        if self._task:
            await self._task

    async def _run(self):
        # Continuously process requests from the queue
        while self.running or self.queue:
            if not self.queue:
                await asyncio.sleep(0.01)
                continue
            req = self.queue.popleft()
            self.processing += 1
            req.started_at = time.time()
            # simulate service time
            service_time = random.expovariate(1.0 / self.mean_service_time)
            await asyncio.sleep(service_time)
            req.ended_at = time.time()
            latency = req.ended_at - req.created_at
            self.latencies.append(latency)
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
        # Returns (accepted: bool, server_id or None)
        if self.strategy == 'round_robin':
            # simple round robin across servers
            server = self.servers[self._rr_index % len(self.servers)]
            self._rr_index += 1
            ok = await server.accept_request(req)
            return ok, server.server_id if ok else None

        if self.strategy == 'weighted':
            # weighted round robin (expand list)
            total = sum(self.weights)
            pick = random.uniform(0, total)
            running = 0
            for s, w in zip(self.servers, self.weights):
                running += w
                if pick <= running:
                    ok = await s.accept_request(req)
                    return ok, s.server_id if ok else None
            # fallback
            s = self.servers[-1]
            ok = await s.accept_request(req)
            return ok, s.server_id if ok else None

        if self.strategy == 'least_connections':
            # choose server with smallest current queue_length
            s = min(self.servers, key=lambda srv: srv.queue_length())
            ok = await s.accept_request(req)
            return ok, s.server_id if ok else None

        # default: random
        s = random.choice(self.servers)
        ok = await s.accept_request(req)
        return ok, s.server_id if ok else None

async def client_behavior(client_id, duration, arrival_rate, dispatcher, stats):
    """
    Generates requests with exponential inter-arrival times (Poisson process)
    dispatcher should be an async function accepting a Request and returning (accepted, server_id)
    """
    end_time = time.time() + duration
    sent = 0
    while time.time() < end_time:
        inter = random.expovariate(arrival_rate)
        await asyncio.sleep(inter)
        req = Request(client_id, time.time())
        accepted, server_id = await dispatcher(req)
        sent += 1
        stats['sent'] += 1
        if accepted:
            stats['accepted'] += 1
            stats['by_server'][server_id] += 1
        else:
            stats['dropped'] += 1
    return sent

async def direct_dispatcher_factory(servers):
    # direct policy: choose a server with a bias (simulate naive client-side hashing or poor DNS)
    # return a function (req) -> (accepted, server_id)
    weights = [random.uniform(0.1, 1.5) for _ in servers]
    cumulative = []
    s = 0
    for w in weights:
        s += w
        cumulative.append(s)

    async def dispatch(req):
        pick = random.uniform(0, cumulative[-1])
        idx = 0
        while pick > cumulative[idx]:
            idx += 1
        server = servers[idx]
        ok = await server.accept_request(req)
        return ok, server.server_id if ok else None

    return dispatch

async def run_simulation(config):
    # Create servers
    servers = [Server(i, config['mean_service_time'], capacity=config['server_capacity']) for i in range(config['num_servers'])]
    for s in servers:
        await s.start()

    # Dispatcher
    if config['load_balancer']:
        lb = LoadBalancer(servers, strategy=config['lb_strategy'], weights=config.get('server_weights'))
        async def dispatcher(req):
            return await lb.dispatch(req)
    else:
        dispatcher = await direct_dispatcher_factory(servers)

    # Stats
    stats = {
        'start_time': time.time(),
        'sent': 0,
        'accepted': 0,
        'dropped': 0,
        'by_server': defaultdict(int),
    }

    # Launch clients
    client_tasks = []
    for cid in range(config['num_clients']):
        t = asyncio.create_task(client_behavior(cid, config['sim_seconds'], config['arrival_rate_per_client'], dispatcher, stats))
        client_tasks.append(t)

    await asyncio.gather(*client_tasks)

    # stop servers (wait until queued are processed)
    for s in servers:
        await s.stop()

    # Gather server stats
    summary = {
        'total_sent': stats['sent'],
        'total_accepted': stats['accepted'],
        'total_dropped': stats['dropped'],
        'per_server': [],
    }
    for s in servers:
        avg_lat = statistics.mean(s.latencies) if s.latencies else 0
        summary['per_server'].append({
            'server_id': s.server_id,
            'handled': s.handled,
            'dropped': s.dropped,
            'avg_latency': avg_lat,
            'queue_seen': s.queue_length(),
        })
    return summary

def pretty_print_summary(summary, config):
    print("\n--- SIMULATION SUMMARY ---")
    print(f"Mode: {'Load Balancer (' + config['lb_strategy'] + ')' if config['load_balancer'] else 'Direct (no LB)'}")
    print(f"Duration: {config['sim_seconds']}s | Clients: {config['num_clients']} | Servers: {config['num_servers']}")
    print(f"Total sent: {summary['total_sent']} | Accepted: {summary['total_accepted']} | Dropped: {summary['total_dropped']}")
    print("Per server:")
    for ps in summary['per_server']:
        print(f"  Server {ps['server_id']}: handled={ps['handled']}, dropped={ps['dropped']}, avg_latency={ps['avg_latency']:.3f}s")

if __name__ == '__main__':
    # Example runs: run both modes back-to-back to compare
    cfg = CONFIG.copy()
    print("Running simulation WITHOUT load balancer...")
    cfg['load_balancer'] = False
    summary_direct = asyncio.run(run_simulation(cfg))
    pretty_print_summary(summary_direct, cfg)

    print("\nRunning simulation WITH load balancer (round_robin)...")
    cfg2 = CONFIG.copy()
    cfg2['load_balancer'] = True
    cfg2['lb_strategy'] = 'round_robin'
    summary_lb_rr = asyncio.run(run_simulation(cfg2))
    pretty_print_summary(summary_lb_rr, cfg2)

    print("\nRunning simulation WITH load balancer (least_connections)...")
    cfg3 = CONFIG.copy()
    cfg3['load_balancer'] = True
    cfg3['lb_strategy'] = 'least_connections'
    summary_lb_lc = asyncio.run(run_simulation(cfg3))
    pretty_print_summary(summary_lb_lc, cfg3)

    print('\nDone.')
