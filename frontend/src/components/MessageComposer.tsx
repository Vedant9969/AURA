import { useRef, useState, type ChangeEvent, type KeyboardEvent } from "react";
import { ArrowUp, Paperclip, X } from "lucide-react";
import type { AttachmentData } from "../api/types";
import { formatBytes, readTextAttachment } from "../utils/attachments";

interface MessageComposerProps {
  disabled: boolean;
  placeholder: string;
  onSend: (text: string, attachment?: AttachmentData | null) => Promise<void>;
}

export function MessageComposer({ disabled, placeholder, onSend }: MessageComposerProps) {
  const [text, setText] = useState("");
  const [attachment, setAttachment] = useState<AttachmentData | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const adjustHeight = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "44px";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  };

  const handleSubmit = async () => {
    if (disabled) return;
    if (!text.trim() && !attachment) return;
    const currentText = text;
    const currentAttachment = attachment;
    setText("");
    setAttachment(null);
    setFileError(null);
    if (textareaRef.current) {
      textareaRef.current.style.height = "44px";
    }
    await onSend(currentText, currentAttachment);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSubmit();
    }
  };

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const parsed = await readTextAttachment(file);
      setAttachment(parsed);
      setFileError(null);
    } catch (err) {
      setAttachment(null);
      setFileError(err instanceof Error ? err.message : "Could not read attached file.");
    }
  };

  const canSend = !disabled && (text.trim().length > 0 || attachment !== null);

  return (
    <div className="composer-wrap">
      {fileError && (
        <div className="composer-error" role="alert">
          <span>{fileError}</span>
          <button
            type="button"
            className="attachment-remove"
            onClick={() => setFileError(null)}
            aria-label="Dismiss attachment error"
          >
            <X size={14} />
          </button>
        </div>
      )}

      <div className="composer-box">
        {attachment && (
          <div className="attachment-pill-row">
            <div className="attachment-pill">
              <Paperclip size={13} />
              <span>{attachment.name}</span>
              <span>({formatBytes(attachment.sizeBytes)})</span>
              <button
                type="button"
                className="attachment-remove"
                onClick={() => setAttachment(null)}
                aria-label={`Remove ${attachment.name}`}
              >
                <X size={13} />
              </button>
            </div>
          </div>
        )}

        <textarea
          ref={textareaRef}
          className="composer-textarea"
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            adjustHeight();
          }}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          aria-label="Message input"
          rows={1}
          disabled={disabled}
        />

        <div className="composer-actions">
          <div className="composer-left">
            <input
              ref={fileInputRef}
              type="file"
              accept=".txt,.md,.csv"
              style={{ display: "none" }}
              onChange={(e) => void handleFileChange(e)}
              aria-label="Attach text document"
            />
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => fileInputRef.current?.click()}
              disabled={disabled}
              title="Attach .txt, .md, or .csv file"
              aria-label="Attach document"
            >
              <Paperclip size={15} />
              <span>Attach</span>
            </button>
          </div>

          <div className="composer-right">
            <span className="keyboard-hint">Enter to send · Shift+Enter for newline</span>
            <button
              type="button"
              className="btn btn-mint btn-icon"
              onClick={() => void handleSubmit()}
              disabled={!canSend}
              aria-label="Send message"
              title="Send message"
            >
              <ArrowUp size={16} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
