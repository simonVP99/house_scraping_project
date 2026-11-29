import { useState } from "react";
import { Check, Download, Printer, Share2, ExternalLink } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import ConformalBandGauge from "./ConformalBandGauge";
import Comparables from "./Comparables";
import FeatureContext from "./FeatureContext";
import ShapWaterfall from "./ShapWaterfall";
import WhatIfSimulator from "./WhatIfSimulator";
import ValuationBreakdown from "./ValuationBreakdown";
import { exportComparablesCsv } from "@/lib/csv";
import type { PredictionResult } from "../types/prediction";
import {
  formatEur,
  formatEurCompact,
  formatEurSigned,
  formatPctSigned,
  formatPsm,
  formatCondition,
  formatNeighbourhood,
} from "../lib/format";

interface Props {
  data: PredictionResult;
  baseFormData?: Record<string, unknown>;
  basePrediction?: number;
  onSimulate?: (nextFormData: Record<string, unknown>) => void;
  onResetSimulation?: () => void;
  isSimulating?: boolean;
  shareUrl?: string | null;
}

export default function PredictionResultCard({
  data,
  baseFormData,
  basePrediction,
  onSimulate,
  onResetSimulation,
  isSimulating = false,
  shareUrl,
}: Props) {
  const [copied, setCopied] = useState(false);
  const { property, prediction } = data;
  const isUnderpriced = prediction.delta_eur != null && prediction.delta_eur > 0;
  const hasBand = prediction.low_eur != null && prediction.high_eur != null;
  const predPsm =
    property.livable_area && property.livable_area > 0
      ? Math.round(prediction.predicted_price / property.livable_area)
      : null;

  const handleCopyShare = () => {
    const link = shareUrl || window.location.href;
    navigator.clipboard?.writeText(link).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  const bandLabel =
    prediction.band_position === "below_band"
      ? "Asking below 80% fair range"
      : prediction.band_position === "above_band"
        ? "Asking above 80% fair range"
        : prediction.band_position === "inside_band"
          ? "Asking inside 80% fair range"
          : null;

  return (
    <div className="space-y-6 stagger-children">
      {/* Hero Verdict Card */}
      <section aria-label="Price prediction result" className="rounded-xl border border-border bg-card p-6">
        <div className="grid grid-cols-1 md:grid-cols-[1fr_auto] gap-6 items-start">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
                Phase-7 Fair Value Estimate
              </p>
              <span className="text-[11px] text-muted-foreground bg-muted px-2 py-0.5 rounded-full">
                {prediction.track === "multimodal"
                  ? `Multimodal · ${prediction.n_photos_used || 6} photos + 5-model ensemble`
                  : "Tabular + Text · 5-model ensemble"}
              </span>
              {prediction.track === "multimodal" &&
                prediction.vision_shift_eur != null &&
                Math.abs(prediction.vision_shift_eur) >= 1000 && (
                  <span
                    className={`text-[11px] font-medium px-2 py-0.5 rounded-full border tabular-nums ${
                      prediction.vision_shift_eur > 0
                        ? "bg-positive/10 text-positive border-positive/25"
                        : "bg-negative/10 text-negative border-negative/25"
                    }`}
                  >
                    Photos {formatEurSigned(prediction.vision_shift_eur)}
                    {prediction.vision_shift_pct != null ? ` (${formatPctSigned(prediction.vision_shift_pct)})` : ""}
                  </span>
                )}
            </div>

            <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 mt-2">
              <p className="font-display text-4xl md:text-5xl font-bold tracking-tight tabular-nums">
                {formatEur(prediction.predicted_price)}
              </p>
              {predPsm != null && (
                <span className="text-sm font-medium text-muted-foreground tabular-nums">
                  {formatPsm(predPsm)}
                </span>
              )}
            </div>

            {prediction.delta_eur != null && prediction.delta_pct != null && (
              <div className="flex flex-wrap items-center gap-2.5 mt-3">
                <span
                  className={`text-base font-semibold tabular-nums ${isUnderpriced ? "text-positive" : "text-negative"}`}
                >
                  {isUnderpriced ? "\u2191" : "\u2193"} {formatEurSigned(prediction.delta_eur)}
                </span>
                <Badge
                  variant={isUnderpriced ? "default" : "destructive"}
                  className={`text-xs font-semibold tabular-nums ${
                    isUnderpriced
                      ? "bg-positive/10 text-positive border border-positive/20 hover:bg-positive/15"
                      : "bg-negative/10 text-negative border border-negative/20 hover:bg-negative/15"
                  }`}
                >
                  {formatPctSigned(prediction.delta_pct)} vs asking {formatEur(property.price)}
                </Badge>
                {bandLabel && (
                  <Badge
                    variant="outline"
                    className={`text-xs font-medium ${
                      prediction.band_position === "below_band"
                        ? "border-positive/30 text-positive bg-positive/5"
                        : prediction.band_position === "above_band"
                          ? "border-negative/30 text-negative bg-negative/5"
                          : "border-border text-muted-foreground"
                    }`}
                  >
                    {bandLabel}
                  </Badge>
                )}
              </div>
            )}
          </div>

          {/* Right-side compact property spec card */}
          <div className="md:text-right text-sm space-y-1 md:max-w-[280px] rounded-lg bg-muted/40 border border-border/60 px-4 py-3">
            {property.address && (
              <p className="font-semibold text-foreground leading-snug line-clamp-2" title={property.address}>
                {property.address}
              </p>
            )}
            <p className="text-xs text-muted-foreground">
              {[
                property.property_type === "HOUSE" ? "House" : property.property_type === "APARTMENT" ? "Apartment" : property.property_type,
                property.livable_area ? `${Math.round(property.livable_area)} m²` : null,
                property.bedrooms ? `${property.bedrooms} bed` : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
            <p className="text-xs text-muted-foreground">
              {[
                property.condition ? formatCondition(property.condition) : null,
                property.energy_label ? `EPC ${property.energy_label}` : null,
                property.year_built ? `Built ${property.year_built}` : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
            {property.neighbourhood && (
              <p className="text-xs font-semibold text-primary pt-0.5">
                {formatNeighbourhood(property.neighbourhood)}
              </p>
            )}
            <div className="flex flex-wrap md:justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={handleCopyShare}
                className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded border border-border bg-card hover:bg-muted text-foreground cursor-pointer transition-colors"
              >
                {copied ? <Check className="w-3 h-3 text-positive" /> : <Share2 className="w-3 h-3" />}
                {copied ? "Link copied" : "Share"}
              </button>
              <button
                type="button"
                onClick={() => window.print()}
                className="no-print inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded border border-border bg-card hover:bg-muted text-foreground transition-colors cursor-pointer"
              >
                <Printer className="w-3 h-3" /> Print / PDF
              </button>
              {data.comparables && data.comparables.properties.length > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    exportComparablesCsv(
                      data.comparables!.properties,
                      property.address || property.neighbourhood || "valuation",
                    )
                  }
                  className="no-print inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded border border-border bg-card hover:bg-muted text-foreground transition-colors cursor-pointer"
                >
                  <Download className="w-3 h-3" /> Comps CSV
                </button>
              )}
              {property.url && (
                <a
                  href={property.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded border border-border bg-card hover:bg-muted text-primary transition-colors"
                >
                  Immoweb <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
          </div>
        </div>

        {/* Issue #25: Rental AVM & investor yield */}
        {prediction.rental?.yield && (
          <div className="mt-4 pt-3.5 border-t border-border/70 grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div className="rounded-lg bg-muted/40 border border-border/70 px-3 py-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                Estimated Market Rent
              </div>
              <div className="text-base font-bold tabular-nums text-foreground mt-0.5">
                {formatEur(prediction.rental.estimated_rent_eur)}
                <span className="text-[11px] font-medium text-muted-foreground ml-1">/mo</span>
              </div>
              <div className="text-[10px] text-muted-foreground tabular-nums">
                80% {formatEurCompact(prediction.rental.rent_low_eur)}–{formatEurCompact(prediction.rental.rent_high_eur)}
                {prediction.rental.rent_per_sqm_eur != null && <> · €{prediction.rental.rent_per_sqm_eur}/m²</>}
              </div>
            </div>
            <div className="rounded-lg bg-muted/40 border border-border/70 px-3 py-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                Gross / Net Yield
              </div>
              <div className="text-base font-bold tabular-nums mt-0.5">
                <span
                  className={
                    prediction.rental.yield.gross_yield_pct >= 4
                      ? "text-positive"
                      : prediction.rental.yield.gross_yield_pct >= 3.5
                        ? "text-warning"
                        : "text-foreground"
                  }
                >
                  {prediction.rental.yield.gross_yield_pct.toFixed(2)}%
                </span>
                <span className="text-[11px] font-medium text-muted-foreground ml-1">
                  / {prediction.rental.yield.net_yield_pct.toFixed(2)}% net
                </span>
              </div>
              <div className="text-[10px] text-muted-foreground tabular-nums">
                {prediction.rental.yield.price_to_rent_ratio.toFixed(1)}× price-to-rent
              </div>
            </div>
            <div className="rounded-lg bg-muted/40 border border-border/70 px-3 py-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                Annual Rent
              </div>
              <div className="text-base font-bold tabular-nums text-foreground mt-0.5">
                {formatEur(prediction.rental.yield.annual_rent_eur)}
              </div>
              <div className="text-[10px] text-muted-foreground tabular-nums">
                on {formatEurCompact(prediction.rental.yield.purchase_price_eur)} asking
              </div>
            </div>
          </div>
        )}

        {/* Issue #5: Gated tail-specialist adjustment notice (only in the tails) */}
        {prediction.tail_experts?.applied && (
          <div className="mt-4 pt-3 border-t border-border/70 flex flex-wrap items-center gap-2 text-[11px]">
            <span className="font-semibold uppercase tracking-wider text-[10px] text-muted-foreground">
              {prediction.tail_experts.band === "high" ? "Luxury Band Specialist" : "Entry-Level Band Specialist"}
            </span>
            <span className="text-muted-foreground">
              ensemble {formatEur(prediction.tail_experts.ensemble_eur)} →{" "}
              <strong className="text-foreground">{formatEur(prediction.predicted_price)}</strong>{" "}
              <span
                className={
                  prediction.tail_experts.shift_eur > 0 ? "text-positive" : "text-negative"
                }
              >
                ({prediction.tail_experts.shift_pct > 0 ? "+" : ""}
                {prediction.tail_experts.shift_pct.toFixed(1)}%)
              </span>
            </span>
          </div>
        )}

        {/* Issue #31: Statbel Asking-to-Sold Closing Estimate & Bid Strategy strip */}
        {prediction.closing_calibration && (
          <div className="mt-4 pt-3.5 border-t border-border/70 grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div className="rounded-lg bg-muted/40 border border-border/70 px-3 py-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                Est. Closing Value (Statbel)
              </div>
              <div className="text-base font-bold tabular-nums text-foreground mt-0.5">
                {formatEur(prediction.closing_calibration.estimated_closing_price_eur)}
                <span className="text-[11px] font-medium text-muted-foreground ml-1.5">
                  (−{prediction.closing_calibration.expected_closing_discount_pct.toFixed(1)}% vs fair ask)
                </span>
              </div>
            </div>
            <div className="rounded-lg bg-positive/5 border border-positive/25 px-3 py-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-positive">
                Suggested Buyer Bid Range
              </div>
              <div className="text-base font-bold tabular-nums text-positive mt-0.5">
                {formatEur(prediction.closing_calibration.bid_range_low_eur)} –{" "}
                {formatEur(prediction.closing_calibration.bid_range_high_eur)}
              </div>
            </div>
            <div className="rounded-lg bg-muted/40 border border-border/70 px-3 py-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                {prediction.closing_calibration.sector_deed_benchmark
                  ? `Statbel Sector Deeds (${prediction.closing_calibration.sector_deed_benchmark.deed_transactions} deeds)`
                  : `Statbel Gent Deeds (${prediction.closing_calibration.city_deed_benchmark?.period ?? "2026"})`}
              </div>
              <div className="text-sm font-semibold tabular-nums text-foreground mt-0.5">
                {prediction.closing_calibration.sector_deed_benchmark
                  ? `P50 ${formatEur(prediction.closing_calibration.sector_deed_benchmark.deed_p50_latest_eur)} (IQR ${formatEur(prediction.closing_calibration.sector_deed_benchmark.deed_p25_latest_eur)}–${formatEur(prediction.closing_calibration.sector_deed_benchmark.deed_p75_latest_eur)})`
                  : prediction.closing_calibration.city_deed_benchmark
                    ? `P50 ${formatEur(prediction.closing_calibration.city_deed_benchmark.p50_eur)}`
                    : "—"}
              </div>
            </div>
          </div>
        )}

        {/* Listing Photo Strip when photos were analyzed */}
        {property.photo_urls && property.photo_urls.length > 0 && (
          <div className="mt-5 pt-4 border-t border-border/70 space-y-2">
            <div className="flex items-center justify-between text-[11px] text-muted-foreground">
              <span className="font-semibold uppercase tracking-wider">
                Analyzed Listing Photos ({property.photo_urls.length})
              </span>
              {prediction.vision_source && (
                <span>Vision encoder: SigLIP2 + SO400M ({prediction.vision_source.replace(/_/g, " ")})</span>
              )}
            </div>
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
              {property.photo_urls.slice(0, 6).map((src, idx) => (
                <a
                  key={idx}
                  href={src}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="block aspect-[4/3] rounded-lg overflow-hidden border border-border bg-muted hover:opacity-90 transition-opacity"
                >
                  <img
                    src={src}
                    alt={`Listing photo ${idx + 1}`}
                    loading="lazy"
                    className="w-full h-full object-cover"
                  />
                </a>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Plain-English How & Why + 5-Model Ensemble Votes + Flanders Buyer Math + Open-Data Context */}
      <ValuationBreakdown
        predictedPrice={prediction.predicted_price}
        askingPrice={property.price}
        energyLabel={property.energy_label}
        livableArea={property.livable_area}
        narrative={prediction.narrative}
        ensemble={prediction.ensemble}
        environment={data.environment}
      />

      {/* Property Regime Advisory (Mixed-Use Commercial / Investment / Live-Work) */}
      {property.regime?.advisory && (
        <div className="rounded-xl border border-warning/35 bg-warning/8 px-4 py-3 text-xs text-foreground flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <span className="font-semibold text-warning uppercase tracking-wider text-[11px] mr-2">
              {property.regime.label}
            </span>
            <span className="text-muted-foreground">{property.regime.advisory}</span>
          </div>
          <span className="shrink-0 text-[11px] font-medium text-muted-foreground tabular-nums">
            Segment MdAPE ~{property.regime.expected_mdape_pct}%
          </span>
        </div>
      )}

      {/* Cross-Modal JEPA Photo-vs-Specs Honesty Card (when photos ran) */}
      {prediction.jepa && (
        <section
          className={`rounded-xl border p-5 space-y-3 ${
            prediction.jepa.tone === "positive"
              ? "border-positive/30 bg-positive/5"
              : prediction.jepa.tone === "negative"
                ? "border-negative/30 bg-negative/5"
                : prediction.jepa.tone === "warning"
                  ? "border-warning/35 bg-warning/8"
                  : "border-border bg-card"
          }`}
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
                  Cross-Modal JEPA Photo Audit
                </span>
                <span
                  className={`text-xs font-semibold px-2.5 py-0.5 rounded-full border ${
                    prediction.jepa.tone === "positive"
                      ? "bg-positive/15 text-positive border-positive/30"
                      : prediction.jepa.tone === "negative"
                        ? "bg-negative/15 text-negative border-negative/30"
                        : prediction.jepa.tone === "warning"
                          ? "bg-warning/15 text-warning border-warning/30"
                          : "bg-muted text-foreground border-border"
                  }`}
                >
                  {prediction.jepa.verdict_label}
                </span>
              </div>
              <p className="text-xs text-muted-foreground max-w-3xl leading-relaxed">
                {prediction.jepa.summary}
              </p>
              {prediction.jepa.caveats && prediction.jepa.caveats.length > 0 && (
                <div className="space-y-1 pt-1">
                  {prediction.jepa.caveats.map((c) => (
                    <p
                      key={c.code}
                      className={`text-xs rounded px-2.5 py-1 border ${
                        c.severity === "high"
                          ? "bg-negative/8 border-negative/25 text-negative"
                          : "bg-warning/10 border-warning/25 text-warning"
                      }`}
                    >
                      <strong>⚠ {c.label}:</strong> {c.message}
                    </p>
                  ))}
                </div>
              )}
            </div>

            <div className="flex flex-wrap gap-3 text-xs tabular-nums">
              <div className="rounded-lg bg-background/80 border border-border px-3 py-1.5 text-center">
                <p className="text-[10px] uppercase tracking-wider text-muted-foreground">Visual Surprise</p>
                <p className="font-semibold text-foreground">
                  {prediction.jepa.dz_quality > 0 ? "+" : ""}{prediction.jepa.dz_quality.toFixed(2)}σ{" "}
                  <span className="text-muted-foreground font-normal">({Math.round(prediction.jepa.quality_percentile)}th)</span>
                </p>
              </div>
              <div className="rounded-lg bg-background/80 border border-border px-3 py-1.5 text-center">
                <p className="text-[10px] uppercase tracking-wider text-muted-foreground">Contradiction E</p>
                <p className="font-semibold text-foreground">
                  {prediction.jepa.energy_sym.toFixed(2)}{" "}
                  <span className="text-muted-foreground font-normal">({Math.round(prediction.jepa.energy_percentile)}th)</span>
                </p>
              </div>
              <div className="rounded-lg bg-background/80 border border-border px-3 py-1.5 text-center">
                <p className="text-[10px] uppercase tracking-wider text-muted-foreground">Room Spread</p>
                <p className="font-semibold text-foreground">{Math.round(prediction.jepa.cherry_percentile)}th pct</p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-2 pt-1">
            {prediction.jepa.sub_scores.map((s) => (
              <div key={s.axis} className="rounded-md bg-background/70 border border-border/70 px-2.5 py-1.5 text-center">
                <p className="text-[10px] text-muted-foreground truncate">{s.axis}</p>
                <p
                  className={`text-xs font-semibold tabular-nums ${
                    s.z >= 0.45 ? "text-positive" : s.z <= -0.45 ? "text-negative" : "text-foreground"
                  }`}
                >
                  {s.z > 0 ? "+" : ""}{s.z.toFixed(2)}σ
                </p>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Visual Conformal Interval Gauge */}
      {hasBand && (
        <ConformalBandGauge
          predicted={prediction.predicted_price}
          low80={prediction.low_eur!}
          high80={prediction.high_eur!}
          low90={prediction.low_90_eur}
          high90={prediction.high_90_eur}
          asking={property.price}
          halfwidthPct={prediction.interval_halfwidth_pct}
          bandPosition={prediction.band_position}
        />
      )}

      {/* Interactive Renovation / What-If Simulator */}
      {onSimulate && onResetSimulation && baseFormData && basePrediction != null && (
        <WhatIfSimulator
          baseFormData={baseFormData}
          basePrediction={basePrediction}
          currentPrediction={prediction.predicted_price}
          onSimulate={onSimulate}
          onReset={onResetSimulation}
          isPending={isSimulating}
        />
      )}

      {/* TreeSHAP Waterfall */}
      {data.shap && data.shap.features.length > 0 && (
        <ShapWaterfall shap={data.shap} predictedPrice={prediction.predicted_price} />
      )}

      {/* Neighbourhood Percentile Context */}
      {data.context && data.context.length > 0 && (
        <div className="rounded-xl border border-border bg-card p-5">
          <FeatureContext
            data={data.context}
            neighbourhood={property.neighbourhood ? formatNeighbourhood(property.neighbourhood) : null}
          />
        </div>
      )}

      {/* Comparable Properties */}
      {data.comparables && (
        <Comparables
          comparables={data.comparables}
          askingPrice={property.price}
          predictedPrice={prediction.predicted_price}
          livableArea={property.livable_area}
        />
      )}
    </div>
  );
}
