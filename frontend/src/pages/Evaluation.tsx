import type { EvalRunSize, EvalSplit, EvaluationRunRecord } from "../api/types";
import { EvaluationDashboard } from "../components/EvaluationDashboard";

interface EvaluationPageProps {
  runs: EvaluationRunRecord[];
  onRunEvaluation: (config: {
    split: EvalSplit;
    runSize: EvalRunSize;
    includeAblations: boolean;
  }) => EvaluationRunRecord;
}

export function Evaluation({ runs, onRunEvaluation }: EvaluationPageProps) {
  return <EvaluationDashboard runs={runs} onRunEvaluation={onRunEvaluation} />;
}
