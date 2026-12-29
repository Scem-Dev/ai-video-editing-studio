"use client";

import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { UsageSummarySchema, type UsageSummary } from "./schemas";

export interface LiveUsageEntry {
  timestamp?: string;
  project_id?: string | null;
  stage?: string;
  model?: string;
  cost_usd?: number;
  cost_inr?: number;
  cost_inr_with_gst?: number;
  cached?: boolean;
  saved_usd?: number;
  note?: string;
}

export interface LiveUsageSnapshot {
  usage: UsageSummary | null;
  latestEntry: LiveUsageEntry | null;
  lastUpdateAt: number;
  connected: boolean;
}

type Listener = (snap: LiveUsageSnapshot) => void;

interface SharedChannel {
  key: string;
  projectId?: string;
  snapshot: LiveUsageSnapshot;
  listeners: Set<Listener>;
  source: EventSource | null;
  fallbackTimer: ReturnType<typeof setInterval> | null;
}

const channels = new Map<string, SharedChannel>();

function emit(ch: SharedChannel) {
  for (const fn of ch.listeners) {
    fn(ch.snapshot);
  }
}

async function fetchNow(ch: SharedChannel): Promise<void> {
  try {
    const data = await api.getUsage(ch.projectId);
    ch.snapshot = {
      ...ch.snapshot,
      usage: data,
    };
    emit(ch);
  } catch {
    // keep quiet if backend is restarting
  }
}

function startChannel(ch: SharedChannel) {
  if (typeof window === "undefined") return;

  // Immediate HTTP fetch so first paint is instant even before SSE flushes
  void fetchNow(ch);

  const openStream = () => {
    if (ch.source) {
      ch.source.close();
      ch.source = null;
    }
    const es = new EventSource(api.usageEventsUrl(ch.projectId));
    ch.source = es;

    es.onopen = () => {
      ch.snapshot = { ...ch.snapshot, connected: true };
      emit(ch);
    };

    es.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data);
        if (!parsed || parsed.type === "heartbeat") return;
        if (parsed.summary) {
          const valid = UsageSummarySchema.safeParse(parsed.summary);
          if (valid.success) {
            const isLiveDelta = parsed.type === "update" && parsed.latest_entry;
            ch.snapshot = {
              usage: valid.data,
              latestEntry: isLiveDelta ? (parsed.latest_entry as LiveUsageEntry) : ch.snapshot.latestEntry,
              lastUpdateAt: isLiveDelta ? Date.now() : ch.snapshot.lastUpdateAt,
              connected: true,
            };
            emit(ch);
          }
        }
      } catch {
        // ignore malformed SSE chunk
      }
    };

    es.onerror = () => {
      ch.snapshot = { ...ch.snapshot, connected: false };
      emit(ch);
    };
  };

  openStream();

  // Safety-net fallback poll ONLY when SSE is disconnected (zero overhead while stream is healthy)
  ch.fallbackTimer = setInterval(() => {
    if (!ch.snapshot.connected) {
      void fetchNow(ch);
    }
  }, 4000);
}

function stopChannel(ch: SharedChannel) {
  if (ch.source) {
    ch.source.close();
    ch.source = null;
  }
  if (ch.fallbackTimer) {
    clearInterval(ch.fallbackTimer);
    ch.fallbackTimer = null;
  }
  channels.delete(ch.key);
}

function acquireChannel(projectId?: string): SharedChannel {
  const key = projectId || "__global__";
  let ch = channels.get(key);
  if (!ch) {
    ch = {
      key,
      projectId,
      snapshot: {
        usage: null,
        latestEntry: null,
        lastUpdateAt: 0,
        connected: false,
      },
      listeners: new Set(),
      source: null,
      fallbackTimer: null,
    };
    channels.set(key, ch);
    startChannel(ch);
  }
  return ch;
}

/**
 * Subscribe to real-time Gemini API cost updates pushed over SSE the instant each AI reply completes.
 * Multiple components sharing the same `projectId` reuse a single EventSource connection.
 */
export function useLiveApiUsage(projectId?: string, refreshTrigger = 0) {
  const [snap, setSnap] = useState<LiveUsageSnapshot>(() => {
    const existing = channels.get(projectId || "__global__");
    return (
      existing?.snapshot || {
        usage: null,
        latestEntry: null,
        lastUpdateAt: 0,
        connected: false,
      }
    );
  });
  const [refreshing, setRefreshing] = useState(false);

  useEffect(() => {
    const ch = acquireChannel(projectId);
    setSnap(ch.snapshot);
    const listener: Listener = (next) => setSnap(next);
    ch.listeners.add(listener);
    return () => {
      ch.listeners.delete(listener);
      if (ch.listeners.size === 0) {
        stopChannel(ch);
      }
    };
  }, [projectId]);

  const refresh = useCallback(async () => {
    const ch = channels.get(projectId || "__global__");
    if (!ch) return;
    setRefreshing(true);
    try {
      await fetchNow(ch);
    } finally {
      setRefreshing(false);
    }
  }, [projectId]);

  useEffect(() => {
    if (refreshTrigger > 0) {
      void refresh();
    }
  }, [refreshTrigger, refresh]);

  return {
    usage: snap.usage,
    latestEntry: snap.latestEntry,
    lastUpdateAt: snap.lastUpdateAt,
    connected: snap.connected,
    refreshing,
    refresh,
  };
}
