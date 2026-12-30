"""Non-generating Fish API credit check. Unknown or empty balances block new purchases."""
import asyncio
from decimal import Decimal, InvalidOperation
import json
import time

import aiohttp


async def fish_funded(api_key):
    """Return True, False or None. Do not record the response, account data or key."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10),
                trust_env=False, cookie_jar=aiohttp.DummyCookieJar()) as session:
            async with session.get("https://api.fish.audio/wallet/self/api-credit",
                                   headers={"Authorization": "Bearer " + api_key},
                                   allow_redirects=False) as response:
                if response.status != 200:
                    return None
                raw = bytearray()
                async for part in response.content.iter_chunked(8192):
                    if len(raw) + len(part) > 65536:
                        return None
                    raw.extend(part)
                amount = Decimal(str(json.loads(raw)["available_credit"]))
                return amount > 0 if amount.is_finite() else None
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError, KeyError, TypeError,
            InvalidOperation, RecursionError):
        return None


class CreditCheck:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.last = None
        self.expires = 0
        self.version = None

    async def check(self, keys, *, fresh=False):
        version = keys.version()
        try:
            # Include time waiting for a competing check in the checkout deadline.
            async with asyncio.timeout(5), self.lock:
                if fresh or self.version != version or time.monotonic() >= self.expires:
                    self.last = await fish_funded(keys.fish)
                    self.version = version
                    self.expires = time.monotonic() + (30 if self.last is not None else 5)
                return self.last
        except TimeoutError:
            return None
