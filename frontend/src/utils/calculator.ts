export interface CalcMatch {
  expression: string;
  value: number;
  formatted: string;
}

function formatNumber(n: number): string {
  if (!Number.isFinite(n)) {
    throw new Error("Result is not finite.");
  }
  const rounded = Number(n.toFixed(10));
  return Number.isInteger(rounded) ? String(rounded) : String(rounded);
}

/**
 * Recursive-descent arithmetic evaluator supporting +, -, *, /, ^, and parentheses.
 * Avoids eval/Function completely.
 */
function evaluateArithmetic(expr: string): number {
  let pos = 0;
  const s = expr.replace(/\s+/g, "");
  if (!s || !/^[0-9+\-*/().^]+$/.test(s)) {
    throw new Error("Unsupported characters in expression.");
  }

  function peek(): string {
    return s[pos] ?? "";
  }

  function consume(): string {
    const ch = s[pos];
    pos += 1;
    return ch;
  }

  function parseNumber(): number {
    const start = pos;
    let seenDot = false;
    while (pos < s.length) {
      const ch = s[pos];
      if (ch >= "0" && ch <= "9") {
        pos += 1;
      } else if (ch === "." && !seenDot) {
        seenDot = true;
        pos += 1;
      } else {
        break;
      }
    }
    if (pos === start) {
      throw new Error("Expected number.");
    }
    const val = Number(s.slice(start, pos));
    if (Number.isNaN(val)) {
      throw new Error("Invalid number.");
    }
    return val;
  }

  function parseFactor(): number {
    if (peek() === "+") {
      consume();
      return parseFactor();
    }
    if (peek() === "-") {
      consume();
      return -parseFactor();
    }
    if (peek() === "(") {
      consume();
      const inner = parseExpression();
      if (consume() !== ")") {
        throw new Error("Mismatched parentheses.");
      }
      return inner;
    }
    return parseNumber();
  }

  function parsePower(): number {
    const base = parseFactor();
    if (peek() === "^") {
      consume();
      return Math.pow(base, parsePower());
    }
    return base;
  }

  function parseTerm(): number {
    let left = parsePower();
    while (peek() === "*" || peek() === "/") {
      const op = consume();
      const right = parsePower();
      if (op === "*") {
        left *= right;
      } else {
        if (right === 0) {
          throw new Error("Division by zero.");
        }
        left /= right;
      }
    }
    return left;
  }

  function parseExpression(): number {
    let left = parseTerm();
    while (peek() === "+" || peek() === "-") {
      const op = consume();
      const right = parseTerm();
      left = op === "+" ? left + right : left - right;
    }
    return left;
  }

  const value = parseExpression();
  if (pos !== s.length) {
    throw new Error("Unexpected trailing characters.");
  }
  return value;
}

/**
 * Detect and safely evaluate percentage or arithmetic questions like "What is 18% of 2450?".
 */
export function tryEvaluateMathQuestion(message: string): CalcMatch | null {
  const pctMatch = message.match(
    /(-?\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(-?\d+(?:,\d{3})*(?:\.\d+)?)/i,
  );
  if (pctMatch) {
    const pct = Number(pctMatch[1]);
    const base = Number(pctMatch[2].replace(/,/g, ""));
    const value = (pct / 100) * base;
    return {
      expression: `(${pct} / 100) * ${base}`,
      value,
      formatted: formatNumber(value),
    };
  }

  const normalized = message
    .replace(/\*\*/g, "^")
    .replace(/,/g, "")
    .match(/([(\-\d][\d.+\-*/^()\s]*[\d)])/);

  if (!normalized) {
    return null;
  }

  const candidate = normalized[1].trim();
  if (!/[+\-*/^]/.test(candidate)) {
    return null;
  }

  try {
    const value = evaluateArithmetic(candidate);
    return {
      expression: candidate,
      value,
      formatted: formatNumber(value),
    };
  } catch {
    return null;
  }
}
