import type { Step } from "../hooks/useAnalyse";
import { ProgressSteps } from "./ui/steps";

const ORDER: Step[] = ["uploading", "queued", "running", "done"];

/** Upload → Queue → Analyse → Result, announced through aria-live. */
export function StepProgress({ step }: { step: Step }) {
  return <ProgressSteps steps={["Upload", "Queue", "Analyse", "Result"]} current={step === "idle" ? -1 : step === "done" ? 4 : ORDER.indexOf(step)} label="Check progress" />;
}
