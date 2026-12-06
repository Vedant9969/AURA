import { useEffect, useRef } from "react";
import { BookOpen, Calculator, SlidersHorizontal } from "lucide-react";
import { BASELINE_META } from "../api/demoAdapter";
import type { AttachmentData, ChatMessage, SystemId } from "../api/types";
import { MessageBubble } from "./MessageBubble";
import { MessageComposer } from "./MessageComposer";

interface ChatViewProps {
  systemId: SystemId;
  messages: ChatMessage[];
  loading: boolean;
  onSend: (text: string, attachment?: AttachmentData | null) => Promise<void>;
}

const SUGGESTION_CARDS = [
  {
    title: "Explain RAG",
    description: "Grounded overview adapting to your active style and goals.",
    prompt: "Explain RAG",
    icon: BookOpen,
  },
  {
    title: "Set a preference",
    description: "Update answer length and watch User State history evolve.",
    prompt: "I prefer detailed answers",
    icon: SlidersHorizontal,
  },
  {
    title: "Try the calculator",
    description: "Route an arithmetic question to AURA's calculator tool.",
    prompt: "What is 18% of 2450?",
    icon: Calculator,
  },
] as const;

export function ChatView({ systemId, messages, loading, onSend }: ChatViewProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const baselineInfo = systemId === "aura" ? null : BASELINE_META[systemId];

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, loading]);

  return (
    <div className="chat-workspace">
      {baselineInfo && (
        <div className="baseline-banner">
          <p className="baseline-banner-text">{baselineInfo.description}</p>
          <span className="baseline-banner-badge">Demo Adapter · Independent History</span>
        </div>
      )}

      <div className="chat-scroll">
        {messages.length === 0 ? (
          systemId === "aura" ? (
            <div className="welcome-container">
              <div className="mint-orb" aria-hidden="true" />
              <h2 className="welcome-headline">Meet AURA.</h2>
              <p className="welcome-subtitle">
                An assistant that adapts as your preferences change.
              </p>

              <div className="suggestion-grid">
                {SUGGESTION_CARDS.map((card) => {
                  const Icon = card.icon;
                  return (
                    <button
                      key={card.title}
                      type="button"
                      className="suggestion-card"
                      onClick={() => void onSend(card.prompt)}
                    >
                      <span className="suggestion-title">
                        <Icon size={15} />
                        <span>{card.title}</span>
                      </span>
                      <span className="suggestion-prompt">{card.description}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="welcome-container">
              <h2 className="welcome-headline" style={{ fontSize: "2.1rem" }}>
                {baselineInfo?.title}
              </h2>
              <p className="welcome-subtitle">
                {baselineInfo?.description} Send a prompt below to compare against AURA Agent.
              </p>
            </div>
          )
        ) : (
          <div className="chat-thread">
            {messages.map((msg) => (
              <MessageBubble key={msg.id} message={msg} />
            ))}
            {loading && (
              <div className="loading-row" role="status" aria-live="polite">
                <span className="spinner-dot" aria-hidden="true" />
                <span>
                  {systemId === "aura" ? "AURA is reasoning..." : "Generating baseline response..."}
                </span>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <MessageComposer
        disabled={loading}
        placeholder={
          systemId === "aura"
            ? "Message AURA, set a preference, or ask a calculation..."
            : `Message ${baselineInfo?.title}...`
        }
        onSend={onSend}
      />
    </div>
  );
}
