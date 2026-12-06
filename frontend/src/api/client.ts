import type {
  ChatRequest,
  ChatResponse,
  ErrorResponse,
  HealthResponse,
  Scope,
  StateField,
  StateHistoryResponse,
  StateListResponse,
  StateRevokeResponse,
} from "./types";

const DEFAULT_BASE_URL = "http://127.0.0.1:8000";

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly requestId?: string;
  readonly isNetworkOrTimeout: boolean;

  constructor(
    message: string,
    options: {
      status?: number;
      errorCode?: string;
      requestId?: string;
      isNetworkOrTimeout?: boolean;
    } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = options.status ?? 0;
    this.errorCode = options.errorCode ?? "unknown_error";
    this.requestId = options.requestId;
    this.isNetworkOrTimeout = Boolean(options.isNetworkOrTimeout);
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL as string | undefined;
  const trimmed = (configured ?? "").trim();
  return (trimmed || DEFAULT_BASE_URL).replace(/\/+$/, "");
}

async function requestJson<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number } = {},
): Promise<T> {
  const { timeoutMs = 15000, ...init } = options;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${getApiBaseUrl()}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        ...(init.body ? { "Content-Type": "application/json" } : {}),
        ...(init.headers ?? {}),
      },
    });

    const text = await response.text();
    let payload: unknown = null;
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = null;
      }
    }

    if (!response.ok) {
      const errBody = payload as Partial<ErrorResponse> | null;
      throw new ApiClientError(
        errBody?.detail || `Backend request failed (${response.status}).`,
        {
          status: response.status,
          errorCode: errBody?.error_code || `http_${response.status}`,
          requestId: errBody?.request_id,
        },
      );
    }

    return payload as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError("Request timed out while waiting for the AURA backend.", {
        errorCode: "timeout",
        isNetworkOrTimeout: true,
      });
    }
    throw new ApiClientError("Could not reach the AURA FastAPI backend.", {
      errorCode: "network_unavailable",
      isNetworkOrTimeout: true,
    });
  } finally {
    window.clearTimeout(timer);
  }
}

export const auraApiClient = {
  getBaseUrl: getApiBaseUrl,

  async getHealth(): Promise<HealthResponse> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 3500);
    try {
      const response = await fetch(`${getApiBaseUrl()}/health`, {
        method: "GET",
        signal: controller.signal,
      });
      const data = (await response.json()) as HealthResponse;
      return data;
    } catch {
      throw new ApiClientError("Backend health check failed.", {
        errorCode: "health_unreachable",
        isNetworkOrTimeout: true,
      });
    } finally {
      window.clearTimeout(timer);
    }
  },

  chat(payload: ChatRequest): Promise<ChatResponse> {
    return requestJson<ChatResponse>("/chat", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 65000,
    });
  },

  getUserState(userId: string, activeOnly = true): Promise<StateListResponse> {
    const encoded = encodeURIComponent(userId);
    return requestJson<StateListResponse>(
      `/state/${encoded}?active_only=${activeOnly ? "true" : "false"}`,
      { method: "GET", timeoutMs: 10000 },
    );
  },

  getUserStateHistory(userId: string): Promise<StateHistoryResponse> {
    const encoded = encodeURIComponent(userId);
    return requestJson<StateHistoryResponse>(`/state/${encoded}/history`, {
      method: "GET",
      timeoutMs: 10000,
    });
  },

  revokeUserState(
    userId: string,
    field: StateField,
    scope?: Scope,
  ): Promise<StateRevokeResponse> {
    const encoded = encodeURIComponent(userId);
    const query = scope ? `?scope=${encodeURIComponent(scope)}` : "";
    return requestJson<StateRevokeResponse>(`/state/${encoded}/${field}${query}`, {
      method: "DELETE",
      timeoutMs: 10000,
    });
  },
};
