# Config for Data Collector
import os as _sgbuilder_os
ETHERSCAN_API_KEYS = [item.strip() for item in _sgbuilder_os.getenv("ETHERSCAN_API_KEYS", "").split(',') if item.strip()]
ENDPOINTS = [item.strip() for item in _sgbuilder_os.getenv("ETH_RPC_URLS", "").split(',') if item.strip()]
ADDR_BLACKLIST = [
    "0x0000000000000000000000000000000000000000",
]
# DEFAULT_PROXIES = {
#     "http": "http://127.0.0.1:10809",
#     "https": "http://127.0.0.1:10809",
# }

DEFAULT_PROXIES = None