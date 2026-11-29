import { useState, useEffect, useRef } from "react";
import { useSearchParams } from "react-router-dom";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { useUrlPrediction, useFormPrediction, useRuntimeStatus } from "../hooks/usePrediction";
import PredictionResultCard from "./PredictionResult";
import FeatureForm from "./FeatureForm";
import type { PredictionResult } from "../types/prediction";

export default function UrlAnalyzer() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialUrl = searchParams.get("url") || "";
  const [url, setUrl] = useState(initialUrl);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [baselineResult, setBaselineResult] = useState<PredictionResult | null>(null);
  const urlMutation = useUrlPrediction();
  const formMutation = useFormPrediction();
  const { data: runtime } = useRuntimeStatus();
  const autoRanRef = useRef(false);

  const runUrl = (raw: string) => {
    const cleaned = raw.trim();
    if (!cleaned) return;
    setSearchParams({ mode: "url", url: cleaned }, { replace: true });
    urlMutation.mutate(cleaned, {
      onSuccess: (data) => {
        setResult(data);
        setBaselineResult(data);
      },
    });
  };

  useEffect(() => {
    if (!autoRanRef.current && initialUrl.trim()) {
      autoRanRef.current = true;
      runUrl(initialUrl);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleUrlSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    runUrl(url);
  };

  const handleRepredict = (formData: Record<string, unknown>) => {
    formMutation.mutate(formData, {
      onSuccess: (data) => setResult(data),
    });
  };

  const handleResetSimulation = () => {
    if (baselineResult) setResult(baselineResult);
  };

  const isPending = urlMutation.isPending || formMutation.isPending;
  const error = urlMutation.error || formMutation.error;
  const shareUrl = url.trim()
    ? `${window.location.origin}/predict?mode=url&url=${encodeURIComponent(url.trim())}`
    : null;

  return (
    <div className="space-y-6">
      {/* URL input card */}
      <form onSubmit={handleUrlSubmit} className="rounded-xl border border-border bg-card p-6 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="immoweb-url" className="block text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            Immoweb Listing URL or ID
          </label>
          {runtime && (
            <span
              className={`inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-0.5 rounded-full border ${
                runtime.url_fetch_available
                  ? "bg-positive/10 text-positive border-positive/25"
                  : "bg-warning/10 text-warning border-warning/30"
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  runtime.url_fetch_available ? "bg-positive" : "bg-warning"
                }`}
              />
              {runtime.label}
            </span>
          )}
        </div>
        <div className="flex flex-col sm:flex-row gap-2">
          <Input
            id="immoweb-url"
            type="text"
            placeholder="https://www.immoweb.be/nl/zoekertje/... or bare listing ID (e.g. 21954447)"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            className="flex-1"
            aria-describedby={error ? "url-error" : undefined}
          />
          <Button type="submit" disabled={isPending} className="shrink-0">
            {urlMutation.isPending ? (
              <span className="flex items-center gap-2">
                <span className="h-3.5 w-3.5 border-2 border-primary-foreground/30 border-t-primary-foreground rounded-full animate-spin" />
                Analyzing...
              </span>
            ) : "Analyze Listing"}
          </Button>
        </div>
        <p className="text-xs text-muted-foreground">
          {runtime && !runtime.url_fetch_available
            ? "Mac multimodal worker is currently offline (cloud IPs are blocked by Immoweb). Switch to Manual Entry or try again when the Mac worker is online."
            : "Parses full specs, description & up to 6 listing photos, runs SigLIP2 + JEPA honesty audit, 5-model ensemble, TreeSHAP & local comparables."}
        </p>
        {error && (
          <p id="url-error" className="text-sm text-negative" role="alert">
            {error.message}
          </p>
        )}
      </form>

      {/* Loading skeleton */}
      {isPending && !result && (
        <div className="rounded-xl border border-border bg-card p-6 space-y-5" aria-label="Loading prediction" role="status">
          <div className="space-y-2.5">
            <div className="h-3 w-36 bg-muted rounded animate-warm-pulse" />
            <div className="h-12 w-56 bg-muted rounded animate-warm-pulse" />
            <div className="h-5 w-72 bg-muted rounded animate-warm-pulse" />
          </div>
          <div className="h-20 w-full bg-muted/60 rounded-lg animate-warm-pulse" />
          <span className="sr-only">Loading prediction results...</span>
        </div>
      )}

      {/* Empty state */}
      {!result && !isPending && (
        <div className="rounded-xl border border-dashed border-border bg-card/40 py-14 px-6 text-center animate-fade-in">
          <p className="font-display text-2xl text-foreground/45 font-normal">
            Paste any Ghent Immoweb URL or listing ID
          </p>
          <p className="text-sm text-muted-foreground mt-2.5 max-w-lg mx-auto leading-relaxed">
            Inspect the full valuation breakdown: plain-English drivers, all 5 ensemble votes,
            80%/90% conformal range, JEPA photo audit, Flanders all-in buyer costs, TreeSHAP waterfall,
            and nearby comparable dossiers.
          </p>
        </div>
      )}

      {/* Results */}
      {result && (
        <div className="space-y-6">
          <PredictionResultCard
            data={result}
            baseFormData={baselineResult?.form_data ?? result.form_data}
            basePrediction={baselineResult?.prediction.predicted_price ?? result.prediction.predicted_price}
            onSimulate={handleRepredict}
            onResetSimulation={handleResetSimulation}
            isSimulating={formMutation.isPending}
            shareUrl={shareUrl}
          />
          <div className="rounded-xl border border-border bg-card p-5">
            <FeatureForm
              formData={result.form_data}
              onRepredict={handleRepredict}
              isPending={formMutation.isPending}
            />
          </div>
        </div>
      )}
    </div>
  );
}
