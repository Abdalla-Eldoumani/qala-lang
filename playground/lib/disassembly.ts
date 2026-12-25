export interface Instruction {
  offset: number;
  op: string;
  operand: string;
  line: number | null;
}

export interface Chunk {
  id: number;
  name: string;
  rows: Instruction[];
}

// Reads the compiler's listing back into rows, one chunk for each function.
export function chunksOf(listing: string): Chunk[] {
  const chunks: Chunk[] = [];
  for (const text of listing.split("\n")) {
    const head = /^== chunk: (.+) \(fn_id (\d+)\) ==$/.exec(text);
    if (head) {
      chunks.push({ id: Number(head[2]), name: head[1], rows: [] });
      continue;
    }
    const row = /^\s*(\d+)\s+(\S+)\s*(.*?)\s*(?:; line (\d+))?$/.exec(text);
    if (row) {
      chunks[chunks.length - 1]?.rows.push({
        offset: Number(row[1]), op: row[2], operand: row[3], line: row[4] ? Number(row[4]) : null,
      });
    }
  }
  return chunks;
}
