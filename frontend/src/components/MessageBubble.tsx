import { Fragment, type ReactNode } from "react";
import { Paperclip } from "lucide-react";
import type { ChatMessage } from "../api/types";
import { formatBytes } from "../utils/attachments";

function renderInline(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={idx}>{part.slice(1, -1)}</code>;
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

function RichMessageContent({ content }: { content: string }) {
  const segments = content.split(/(```[\s\S]*?```)/g);

  return (
    <div className="rich-text">
      {segments.map((segment, segIdx) => {
        if (segment.startsWith("```") && segment.endsWith("```")) {
          const code = segment.replace(/^```[^\n]*\n?/, "").replace(/\n?```$/, "");
          return (
            <pre key={segIdx}>
              <code>{code}</code>
            </pre>
          );
        }

        const blocks = segment.split(/\n{2,}/).filter((b) => b.trim());
        return blocks.map((block, blockIdx) => {
          const lines = block.split("\n");
          const isBullets = lines.every((line) => /^[-*]\s+/.test(line.trim()));
          const isNumbered = lines.every((line) => /^\d+\.\s+/.test(line.trim()));

          if (isBullets) {
            return (
              <ul key={`${segIdx}-${blockIdx}`}>
                {lines.map((line, i) => (
                  <li key={i}>{renderInline(line.trim().replace(/^[-*]\s+/, ""))}</li>
                ))}
              </ul>
            );
          }

          if (isNumbered) {
            return (
              <ol key={`${segIdx}-${blockIdx}`}>
                {lines.map((line, i) => (
                  <li key={i}>{renderInline(line.trim().replace(/^\d+\.\s+/, ""))}</li>
                ))}
              </ol>
            );
          }

          return <p key={`${segIdx}-${blockIdx}`}>{renderInline(block)}</p>;
        });
      })}
    </div>
  );
}

const TOOL_LABELS: Record<string, string> = {
  calculator: "Calculator",
  document_rag: "Document RAG",
  direct_answer: "Direct Answer",
};

export function MessageBubble({ message }: { message: ChatMessage }) {
  const meta = message.meta;

  return (
    <div className={`msg-row ${message.role}`}>
      <div className="msg-bubble">
        {message.attachment && (
          <div className="msg-attachment-chip">
            <Paperclip size={13} />
            <span>{message.attachment.name}</span>
            <span>({formatBytes(message.attachment.sizeBytes)})</span>
          </div>
        )}
        <RichMessageContent content={message.content} />
      </div>

      {message.role === "assistant" && meta && (
        <div className="msg-meta">
          <span className="msg-meta-tag">
            {meta.mode === "live_api" ? "Live API" : "Preview Demo"}
          </span>
          {meta.selectedTool && (
            <span className="msg-meta-tag">
              Tool: {TOOL_LABELS[meta.selectedTool] ?? meta.selectedTool}
            </span>
          )}
          {typeof meta.memoryCount === "number" && (
            <span>Memory: {meta.memoryCount}</span>
          )}
          {typeof meta.latencySeconds === "number" && (
            <span>{meta.latencySeconds.toFixed(2)}s</span>
          )}
        </div>
      )}
    </div>
  );
}
