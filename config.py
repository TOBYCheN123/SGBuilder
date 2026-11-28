# Config for Data Collector
import os as _sgbuilder_os
ETHERSCAN_API_KEYS = [item.strip() for item in _sgbuilder_os.getenv("ETHERSCAN_API_KEYS", "").split(',') if item.strip()]
ENDPOINTS = [item.strip() for item in _sgbuilder_os.getenv("ETH_RPC_URLS", "").split(',') if item.strip()]
ADDR_BLACKLIST = [
    "0x0000000000000000000000000000000000000000",
]
PROXY_URL = _sgbuilder_os.getenv("SG_BUILDER_PROXY", "")
DEFAULT_PROXIES = dict.fromkeys(("http", "https"), PROXY_URL) if PROXY_URL else {}

# Config for Account Categorizer
API_URL = _sgbuilder_os.getenv("LLM_API_URL", "")
API_KEY = _sgbuilder_os.getenv("LLM_API_KEY", "")
MODEL_NAME = _sgbuilder_os.getenv("LLM_MODEL", 'deepseek-v3')