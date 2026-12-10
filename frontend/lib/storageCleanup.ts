"use client";

export const LEGACY_CHAT_STORAGE_KEYS = [
  "akshat_ai_stitch_messages_v1",
] as const;

const LEGACY_STORAGE_KEY_PATTERN =
  /^(akshat_ai|portfolio_ai|chat_|conv_|stitch_messages)|(_chat_history|_chat_messages|conversation_id|session_id)$/i;

const LEGACY_INDEXED_DB_PATTERN = /^(akshat|portfolio|chat)/i;

function purgeWebStorage(storage: Storage | undefined): void {
  if (!storage) return;
  try {
    for (const key of LEGACY_CHAT_STORAGE_KEYS) {
      storage.removeItem(key);
    }
    const matchingKeys: string[] = [];
    for (let i = 0; i < storage.length; i += 1) {
      const key = storage.key(i);
      if (key && LEGACY_STORAGE_KEY_PATTERN.test(key)) {
        matchingKeys.push(key);
      }
    }
    for (const key of matchingKeys) {
      storage.removeItem(key);
    }
  } catch {
    // Ignore storage access errors in restricted privacy modes.
  }
}

function purgeChatCookies(): void {
  if (typeof document === "undefined" || !document.cookie) return;
  try {
    const cookies = document.cookie.split(";");
    for (const cookie of cookies) {
      const eqIndex = cookie.indexOf("=");
      const rawName = (eqIndex >= 0 ? cookie.slice(0, eqIndex) : cookie).trim();
      if (rawName && LEGACY_STORAGE_KEY_PATTERN.test(rawName)) {
        document.cookie = `${encodeURIComponent(rawName)}=; Max-Age=0; path=/; SameSite=Lax`;
      }
    }
  } catch {
    // Ignore cookie access errors.
  }
}

function purgeLegacyIndexedDb(): void {
  if (typeof window === "undefined" || !("indexedDB" in window)) return;
  try {
    const idb = window.indexedDB as IDBFactory & {
      databases?: () => Promise<Array<{ name?: string }>>;
    };
    if (typeof idb?.databases === "function") {
      void idb
        .databases()
        .then((dbs) => {
          for (const db of dbs) {
            if (db.name && LEGACY_INDEXED_DB_PATTERN.test(db.name)) {
              idb.deleteDatabase(db.name);
            }
          }
        })
        .catch(() => {
          // Ignore unsupported environments.
        });
    }
  } catch {
    // Ignore IndexedDB security restrictions.
  }
}

/**
 * Scrub any legacy stored chat messages, session IDs, cookies, or IndexedDB
 * caches on app initialization so every page load starts cleanly ephemeral.
 */
export function clearLegacyChatStorage(): void {
  if (typeof window === "undefined") return;
  purgeWebStorage(window.localStorage);
  purgeWebStorage(window.sessionStorage);
  purgeChatCookies();
  purgeLegacyIndexedDb();
}
