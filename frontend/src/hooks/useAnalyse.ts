import { useCallback, useState } from "react";
import { useNavigate } from "react-router-dom";
import { backend } from "../lib/backend";
import type { Check } from "../lib/types";
import { errorText, waitFor } from "../helpers";

export type Step = "idle" | "uploading" | "queued" | "running" | "done";


/** Submit one photo and follow it until the model has answered. */
export function useAnalyse() {
  const navigate = useNavigate();
  const [step, setStep] = useState<Step>("idle");
  const [error, setError] = useState<string | null>(null);
  const [refused, setRefused] = useState<string | null>(null);

  const run = useCallback(async (photo: Blob, binId: string | null, source: "upload" | "camera" = "upload", openResult = true) => {
    setError(null);
    setRefused(null);
    setStep("uploading");
    try {
      const submitted = await backend.submit(photo, binId, source);
      setStep("queued");
      const done: Check = await waitFor(submitted.id, (c) => setStep(c.status === "running" ? "running" : "queued"));
      if (done.status === "failed") {
        setRefused(done.error ?? "This photo could not be checked.");
        setStep("idle");
        return done;
      }
      setStep("done");
      if (openResult) navigate(`/check/${done.id}`);
      return done;
    } catch (e) {
      setError(errorText(e));
      setStep("idle");
      return null;
    }
  }, [navigate]);

  return { step, error, refused, run, busy: step !== "idle" && step !== "done" };
}
