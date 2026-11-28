import sys
import time

sys.path.insert(0, '.')
from utils.config import ETHERSCAN_API_KEYS, ENDPOINTS
from utils.rpc_client import TxListProvider

seed = open('sampled_addresses-0204.txt').read().splitlines()[0]
print('seed:', seed, flush=True)
p = TxListProvider(api_key=ETHERSCAN_API_KEYS[0], endpoint=ENDPOINTS[0])
t0 = time.time()
tl = p.get_addr_tx_list(seed)
print('elapsed %.1fs, tx count: %s' % (time.time() - t0, len(tl) if tl is not None else None), flush=True)
if tl:
    print('sample keys:', list(tl[0].keys()), flush=True)
    print('sample:', {k: tl[0][k] for k in ['source', 'target', 'type', 'trace_type', 'block', 'amount']}, flush=True)
