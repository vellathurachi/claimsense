import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchClaim,
  fetchClaims,
  submitApproval as submitApprovalRequest,
  streamTriage,
  type TriageEvent,
} from "./api";
import { ClaimDetail } from "./components/ClaimDetail";
import { ClaimsQueue } from "./components/ClaimsQueue";
import type {
  ApprovalIn,
  ClaimDetail as ClaimDetailData,
  ClaimSummary,
} from "./types";

const apiUrl = (
  import.meta.env.VITE_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export function App() {
  const [claims, setClaims] = useState<ClaimSummary[]>([]);
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [claimDetail, setClaimDetail] = useState<ClaimDetailData | null>(null);
  const [claimsLoading, setClaimsLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [claimsError, setClaimsError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [triageError, setTriageError] = useState<string | null>(null);
  const [triageEvents, setTriageEvents] = useState<TriageEvent[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [claimsReload, setClaimsReload] = useState(0);
  const [detailReload, setDetailReload] = useState(0);
  const triageController = useRef<AbortController | null>(null);

  const handleTriageEvent = useCallback((event: TriageEvent) => {
    setTriageEvents((current) => [...current, event]);
    if (event.type === "error") {
      setTriageError(event.data.message);
    }
  }, []);

  const loadClaims = useCallback(async (signal: AbortSignal) => {
    setClaimsLoading(true);
    setClaimsError(null);
    try {
      const result = await fetchClaims(signal);
      setClaims(result);
      setSelectedClaimId((current) => {
        if (current && result.some((claim) => claim.claim_id === current)) {
          return current;
        }
        return result[0]?.claim_id ?? null;
      });
    } catch (error) {
      if (!isAbortError(error)) {
        setClaimsError(errorMessage(error));
      }
    } finally {
      if (!signal.aborted) {
        setClaimsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadClaims(controller.signal);
    return () => controller.abort();
  }, [claimsReload, loadClaims]);

  useEffect(() => {
    if (!selectedClaimId) {
      setClaimDetail(null);
      setDetailLoading(false);
      return;
    }

    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);
    void fetchClaim(selectedClaimId, controller.signal)
      .then(setClaimDetail)
      .catch((error: unknown) => {
        if (!isAbortError(error)) {
          setClaimDetail(null);
          setDetailError(errorMessage(error));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setDetailLoading(false);
        }
      });

    return () => controller.abort();
  }, [selectedClaimId, detailReload]);

  useEffect(
    () => () => {
      triageController.current?.abort();
    },
    [],
  );

  const startTriage = useCallback(
    (claimId: string) => {
      if (triageController.current) {
        return;
      }
      const controller = new AbortController();
      triageController.current = controller;
      setTriageEvents([]);
      setTriageError(null);
      setIsStreaming(true);

      void streamTriage(claimId, handleTriageEvent, controller.signal)
        .catch((error: unknown) => {
          if (!isAbortError(error)) {
            setTriageError(errorMessage(error));
          }
        })
        .finally(() => {
          if (triageController.current === controller) {
            triageController.current = null;
            setIsStreaming(false);
          }
        });
    },
    [handleTriageEvent],
  );

  const submitApproval = useCallback(
    (threadId: string, payload: ApprovalIn) => {
      if (triageController.current) {
        return;
      }
      const controller = new AbortController();
      triageController.current = controller;
      setTriageError(null);
      setIsStreaming(true);

      void submitApprovalRequest(
        threadId,
        payload,
        handleTriageEvent,
        controller.signal,
      )
        .catch((error: unknown) => {
          if (!isAbortError(error)) {
            setTriageError(errorMessage(error));
          }
        })
        .finally(() => {
          if (triageController.current === controller) {
            triageController.current = null;
            setIsStreaming(false);
          }
        });
    },
    [handleTriageEvent],
  );

  const stopTriage = useCallback(() => {
    const controller = triageController.current;
    triageController.current = null;
    controller?.abort();
    setIsStreaming(false);
  }, []);

  const selectClaim = useCallback(
    (claimId: string) => {
      stopTriage();
      setTriageEvents([]);
      setTriageError(null);
      setSelectedClaimId(claimId);
    },
    [stopTriage],
  );

  return (
    <main className="app-shell">
      <header className="app-header">
        <div className="brand-lockup">
          <span className="brand-mark" aria-hidden="true">
            C
          </span>
          <div>
            <p className="brand-name">ClaimSense</p>
            <p className="brand-subtitle">Claims triage workspace</p>
          </div>
        </div>
        <div className="header-meta" title={apiUrl}>
          <span className="connection-dot" aria-hidden="true" />
          <span>API configured</span>
        </div>
      </header>

      <p className="workspace-title">Claims operations</p>
      <div className="workspace-grid">
        <ClaimsQueue
          claims={claims}
          error={claimsError}
          loading={claimsLoading}
          onRetry={() => setClaimsReload((current) => current + 1)}
          onSelectClaim={selectClaim}
          selectedClaimId={selectedClaimId}
        />
        <ClaimDetail
          claim={claimDetail}
          error={detailError}
          isStreaming={isStreaming}
          loading={detailLoading}
          onRetryLoad={() => setDetailReload((current) => current + 1)}
          onRetryTriage={() => {
            if (selectedClaimId) {
              startTriage(selectedClaimId);
            }
          }}
          onStartTriage={startTriage}
          onStopTriage={stopTriage}
          onSubmitApproval={submitApproval}
          triageError={triageError}
          triageEvents={triageEvents}
        />
      </div>
    </main>
  );
}

