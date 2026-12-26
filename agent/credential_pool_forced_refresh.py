"""Forced refresh of the credential-pool entry behind a refused request."""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

logger = logging.getLogger(__name__)


class CredentialPoolForcedRefreshMixin:
    def try_refresh_current(self) -> Optional[PooledCredential]:
        with self._lock:
            return self._try_refresh_current_unlocked()

    def try_refresh_matching(
        self,
        api_key_hint: Optional[str] = None,
        credential_id: Optional[str] = None,
    ) -> Optional[PooledCredential]:
        """Force-refresh the entry that supplied the failed request.

        Direct integrations may reload the pool after a request failed, so
        ``current_id`` cannot identify the issuing credential. With no hint,
        select WITHOUT the normal proactive refresh: the forced refresh below
        must consume a rotating refresh token exactly once.

        Anthropic: the refused token names its own row, so a row holding it wins over
        *credential_id*. The per-request resolver can send another seat's token without
        rebinding the agent's entry id, and that id then names a healthy seat.
        """
        with self._lock:
            entry = self._find(lambda e: e.id == credential_id) if credential_id else None
            if (
                self.provider == "anthropic" and entry is not None and api_key_hint
                and entry.runtime_api_key != api_key_hint
            ):
                entry = self._anthropic_entry_holding(api_key_hint) or entry
            if entry is None:
                if api_key_hint:
                    entry = self._find(lambda e: e.runtime_api_key == api_key_hint)
                else:
                    entry = self._current_unlocked() or self._select_unlocked(refresh=False, count=False)[0]
            if entry is None:
                return None
            self._current_id = entry.id
            return self._try_refresh_current_unlocked(failed_key=api_key_hint)

    def _anthropic_entry_holding(self, token: str) -> Optional[PooledCredential]:
        """The row whose current access token is *token*, in this pool or in the store.

        The resolver reads the store on every request, so a long-lived agent can send a token
        its own pool has not loaded yet. Only the matching row is synced: adopting the others
        here would make the caller's fallback spend a refresh a peer has already done.
        """
        entry = self._find(lambda e: e.runtime_api_key == token)
        if entry is not None:
            return entry
        try:
            from agent.credential_pool import read_credential_pool
            row_id = next(
                (row.get("id") for row in read_credential_pool(self.provider)
                 if isinstance(row, dict) and row.get("access_token") == token),
                None,
            )
        except Exception:
            logger.debug("Failed to look up a refused Anthropic token in the pool store", exc_info=True)
            return None
        entry = self._find(lambda e: e.id == row_id) if row_id else None
        return self._sync_entry_from_pool_store(entry) if entry is not None else None

    def _try_refresh_current_unlocked(self, failed_key: Optional[str] = None) -> Optional[PooledCredential]:
        entry = self._current_unlocked()
        if entry is None:
            return None
        refreshed = self._refresh_entry(entry, force=True, failed_key=failed_key)
        if refreshed is not None:
            self._current_id = refreshed.id
        return refreshed
