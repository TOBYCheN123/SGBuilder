# Config for Data Collector
import os as _sgbuilder_os
ETHERSCAN_API_KEYS = [item.strip() for item in _sgbuilder_os.getenv("ETHERSCAN_API_KEYS", "").split(',') if item.strip()]
ENDPOINTS = [item.strip() for item in _sgbuilder_os.getenv("ETH_RPC_URLS", "").split(',') if item.strip()]
ADDR_BLACKLIST = [
    "0x0000000000000000000000000000000000000000",
]
DEFAULT_PROXIES = dict.fromkeys(('http', 'https'), _sgbuilder_os.getenv("SG_BUILDER_PROXY", "")) if _sgbuilder_os.getenv("SG_BUILDER_PROXY", "") else {}

# DEFAULT_PROXIES = None