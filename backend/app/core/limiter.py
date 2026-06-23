from slowapi import Limiter
from slowapi.util import get_remote_address

# In-memory storage (this stack has no Redis). Fail-open on backend errors so a
# limiter hiccup never blocks game traffic.
limiter = Limiter(key_func=get_remote_address, swallow_errors=True)
