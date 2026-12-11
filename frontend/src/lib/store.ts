/**
 * Tiny IndexedDB key-value store for the browser-only mode (checks as JSON, images as Blobs).
 * Falls back to memory when IndexedDB is unavailable (private windows, some previews).
 */
type StoreName = "checks" | "files" | "bins";

class MemoryStore {
  private data: Record<StoreName, Map<string, unknown>> = { checks: new Map(), files: new Map(), bins: new Map() };
  async put(store: StoreName, key: string, value: unknown) {
    this.data[store].set(key, value);
  }
  async get<T>(store: StoreName, key: string): Promise<T | undefined> {
    return this.data[store].get(key) as T | undefined;
  }
  async all<T>(store: StoreName): Promise<T[]> {
    return [...this.data[store].values()] as T[];
  }
  async delete(store: StoreName, key: string) {
    this.data[store].delete(key);
  }
}

class IdbStore {
  constructor(private db: IDBDatabase) {}
  private tx<T>(store: StoreName, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest): Promise<T> {
    return new Promise((resolve, reject) => {
      const req = fn(this.db.transaction(store, mode).objectStore(store));
      req.onsuccess = () => resolve(req.result as T);
      req.onerror = () => reject(req.error);
    });
  }
  put(store: StoreName, key: string, value: unknown) {
    return this.tx<IDBValidKey>(store, "readwrite", (s) => s.put(value, key)).then(() => undefined);
  }
  get<T>(store: StoreName, key: string) {
    return this.tx<T | undefined>(store, "readonly", (s) => s.get(key));
  }
  all<T>(store: StoreName) {
    return this.tx<T[]>(store, "readonly", (s) => s.getAll());
  }
  delete(store: StoreName, key: string) {
    return this.tx<undefined>(store, "readwrite", (s) => s.delete(key)).then(() => undefined);
  }
}

export type KeyValueStore = MemoryStore | IdbStore;

export async function openStore(): Promise<KeyValueStore> {
  try {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open("ecosort-ai", 2);
      req.onupgradeneeded = () => {
        for (const name of ["checks", "files", "bins"] as const)
          if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return new IdbStore(db);
  } catch {
    return new MemoryStore();
  }
}
