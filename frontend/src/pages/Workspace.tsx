import type { AttachmentData, ChatMessage, SystemId } from "../api/types";
import { ChatView } from "../components/ChatView";

interface WorkspaceProps {
  systemId: SystemId;
  messages: ChatMessage[];
  loading: boolean;
  onSend: (text: string, attachment?: AttachmentData | null) => Promise<void>;
}

export function Workspace({ systemId, messages, loading, onSend }: WorkspaceProps) {
  return <ChatView systemId={systemId} messages={messages} loading={loading} onSend={onSend} />;
}
