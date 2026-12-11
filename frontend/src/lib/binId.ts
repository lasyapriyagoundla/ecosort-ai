/** kebab-case id from a bin name plus a short random suffix (matches the server's id pattern). */
export function newBinId(name: string): string {
  const slug = name
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40)
    .replace(/-+$/, "");
  const suffix = Math.random().toString(36).slice(2, 6).padEnd(4, "0");
  return `${slug || "bin"}-${suffix}`;
}
