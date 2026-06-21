import Card from "../components/Card.jsx";

const metrics = [
  ["Accuracy", "Correct Predictions / Total Predictions", "Overall correctness across all classes."],
  ["Precision", "TP / (TP + FP)", "Of the samples predicted as a class, how many were actually that class."],
  ["Recall", "TP / (TP + FN)", "Of the true samples in a class, how many the model found."],
  ["F1-score", "2 x Precision x Recall / (Precision + Recall)", "Balanced score when both false positives and false negatives matter."],
  ["Confusion Matrix", "Rows = true classes, columns = predicted classes", "Shows where the model confuses one LULC class with another."],
  ["IoU", "Intersection / Union", "Segmentation overlap between predicted mask and ground-truth mask."],
  ["Dice Score", "2 x Intersection / Total Pixels", "Segmentation similarity measure, often used with masks."]
];

export default function MetricsGuide() {
  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold text-white">Validation Metrics Explanation</h1>
      <div className="grid gap-4 md:grid-cols-2">
        {metrics.map(([name, formula, explanation]) => (
          <Card key={name} title={name}>
            <div className="formula">{formula}</div>
            <p className="mt-3 text-sm leading-6 text-slate-300">{explanation}</p>
          </Card>
        ))}
      </div>
    </div>
  );
}
