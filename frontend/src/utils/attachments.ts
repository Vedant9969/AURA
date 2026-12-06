import type { AttachmentData } from "../api/types";

const ALLOWED_EXTENSIONS = [".txt", ".md", ".csv"] as const;
const MAX_FILE_BYTES = 256 * 1024;

export function getExtension(fileName: string): string {
  const dot = fileName.lastIndexOf(".");
  return dot >= 0 ? fileName.slice(dot).toLowerCase() : "";
}

export async function readTextAttachment(file: File): Promise<AttachmentData> {
  const ext = getExtension(file.name);
  if (!ALLOWED_EXTENSIONS.includes(ext as (typeof ALLOWED_EXTENSIONS)[number])) {
    throw new Error(
      `Unsupported file type "${ext || "unknown"}". Please attach a .txt, .md, or .csv file.`,
    );
  }
  if (file.size === 0) {
    throw new Error(`File "${file.name}" is empty.`);
  }
  if (file.size > MAX_FILE_BYTES) {
    throw new Error(`File "${file.name}" exceeds the 256 KB local demo attachment limit.`);
  }

  let content: string;
  try {
    content = await file.text();
  } catch {
    throw new Error(`Could not read "${file.name}" as UTF-8 text.`);
  }

  if (!content.trim()) {
    throw new Error(`File "${file.name}" contains only whitespace.`);
  }

  return {
    name: file.name,
    sizeBytes: file.size,
    mimeType: file.type || "text/plain",
    content,
  };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  return `${(bytes / 1024).toFixed(1)} KB`;
}
