import { useEffect } from "react";
import { useParams, Link } from "react-router-dom";
import { ArrowLeft, Download, Printer } from "lucide-react";
import { Button } from "@/components/ui/button";
import { usePropertyDossier } from "@/hooks/useInsights";
import { exportComparablesCsv } from "@/lib/csv";
import {
  formatCondition,
  formatEur,
  formatEurCompact,
  formatEurSigned,
  formatPctSigned,
  formatPsm,
} from "@/lib/format";

function yesNo(v: boolean | null | undefined) {
  if (v === true) return "Yes";
  if (v === false) return "No";
  return "—";
}

function fmtMeters(m: number | null | undefined) {
  if (m == null) return "—";
  return m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`;
}

export default function DossierPrintPage() {
  const { pid } = useParams<{ pid: string }>();
  const { data: dossier, isLoading, error } = usePropertyDossier(pid ?? null);

  useEffect(() => {
    if (dossier?.address) {
      document.title = `Ghent RE Dossier — ${dossier.address}`;
    }
  }, [dossier?.address]);

  if (isLoading) {
    return (
      <div className="max-w-4xl mx-auto p-8 space-y-4">
        <div className="h-8 w-72 bg-muted rounded animate-warm-pulse" />
        <div className="h-48 bg-muted/60 rounded-xl animate-warm-pulse" />
      </div>
    );
  }

  if (error || !dossier) {
    return (
      <div className="max-w-3xl mx-auto p-8 space-y-4">
        <p className="text-sm text-negative">
          Could not load property dossier for ID #{pid}. Only corpus or scraped listings have a full local dossier.
        </p>
        <Link to="/deals" className="text-sm text-primary hover:underline inline-flex items-center gap-1">
          <ArrowLeft className="w-3.5 h-3.5" /> Back to Deal Hunter
        </Link>
      </div>
    );
  }

  const v = dossier.valuation;
  const s = dossier.structure;
  const e = dossier.energy_compliance;
  const env = dossier.environment;
  const av = dossier.availability;
  const cl = dossier.clearing;
  const compRows = dossier.comparables?.properties ?? [];
  const generatedOn = new Date().toISOString().slice(0, 10);

  return (
    <div className="max-w-[820px] mx-auto px-6 py-6 bg-white text-foreground">
      {/* Screen-only toolbar */}
      <div className="no-print flex flex-wrap items-center justify-between gap-3 pb-4 mb-6 border-b border-border">
        <Link to="/deals" className="text-xs text-muted-foreground hover:text-foreground inline-flex items-center gap-1">
          <ArrowLeft className="w-3.5 h-3.5" /> Back to Deal Hunter
        </Link>
        <div className="flex items-center gap-2">
          {compRows.length > 0 && (
            <Button
              variant="outline"
              size="sm"
              className="h-8 text-xs gap-1.5"
              onClick={() => exportComparablesCsv(compRows, `dossier-${dossier.property_id}`)}
            >
              <Download className="w-3.5 h-3.5" /> Export Comps CSV
            </Button>
          )}
          <Button size="sm" className="h-8 text-xs gap-1.5" onClick={() => window.print()}>
            <Printer className="w-3.5 h-3.5" /> Print / Save as PDF
          </Button>
        </div>
      </div>

      {/* PAGE 1: Branded Header + Executive Summary */}
      <header className="flex items-start justify-between gap-4 pb-4 border-b-2 border-primary">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-primary">
            Ghent Real Estate Intelligence · Valuation &amp; Due-Diligence Dossier
          </p>
          <h1 className="font-display text-2xl font-bold tracking-tight mt-1">{dossier.address}</h1>
          <p className="text-xs text-muted-foreground mt-0.5">
            {dossier.neighbourhood || "Ghent"} · Immoweb #{dossier.property_id}
            {dossier.dist_from_center_km != null ? ` · ${dossier.dist_from_center_km.toFixed(1)} km to Korenmarkt` : ""}
          </p>
        </div>
        <div className="text-right text-[11px] text-muted-foreground shrink-0">
          <p className="font-semibold text-foreground">Phase-7 Lean-5 AVM</p>
          <p>Agency-Blind · OOF Holdout</p>
          <p>Generated {generatedOn}</p>
        </div>
      </header>

      {/* Photo strip (same-origin local photos only -> never tainted) */}
      {dossier.photos.length > 0 && (
        <div className="grid grid-cols-4 gap-2 mt-4 print-avoid-break">
          {dossier.photos.slice(0, 4).map((url, idx) => (
            <img
              key={url}
              src={url}
              alt={`${dossier.address} photo ${idx + 1}`}
              className="w-full h-28 object-cover rounded border border-border"
            />
          ))}
        </div>
      )}

      {/* Executive Valuation Metrics */}
      <section className="mt-5 grid grid-cols-4 gap-3 print-avoid-break">
        <div className="rounded-lg border border-border p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">Asking Price</p>
          <p className="font-display text-xl font-bold tabular-nums mt-0.5">
            {v.asking_eur ? formatEur(v.asking_eur) : "—"}
          </p>
          <p className="text-[11px] text-muted-foreground tabular-nums">
            {v.asking_psm ? formatPsm(v.asking_psm) : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-primary/40 bg-primary/5 p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-primary">Phase-7 Fair Value</p>
          <p className="font-display text-xl font-bold tabular-nums mt-0.5">
            {v.predicted_mm_eur ? formatEur(v.predicted_mm_eur) : "—"}
          </p>
          <p className="text-[11px] text-muted-foreground tabular-nums">
            {v.fair_psm ? formatPsm(v.fair_psm) : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-border p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">80% Conformal Band</p>
          <p className="text-sm font-bold tabular-nums mt-1">
            {v.low_80_eur && v.high_80_eur
              ? `${formatEurCompact(v.low_80_eur)} – ${formatEurCompact(v.high_80_eur)}`
              : "—"}
          </p>
          <p className="text-[11px] text-muted-foreground">
            {v.band_position === "below_band"
              ? "Below 80% fair band"
              : v.band_position === "above_band"
                ? "Above 80% fair band"
                : "Inside 80% fair band"}
          </p>
        </div>
        <div className="rounded-lg border border-border p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">Value Gap</p>
          <p
            className={`font-display text-xl font-bold tabular-nums mt-0.5 ${
              (v.delta_eur ?? 0) > 0 ? "text-positive" : (v.delta_eur ?? 0) < 0 ? "text-negative" : ""
            }`}
          >
            {v.delta_pct != null ? formatPctSigned(v.delta_pct) : "—"}
          </p>
          <p className="text-[11px] text-muted-foreground tabular-nums">
            {v.delta_eur != null ? formatEurSigned(v.delta_eur) : "—"}
          </p>
        </div>
      </section>

      {/* Statbel Asking-to-Sold Closing Calibration Banner (Issue #31) */}
      {dossier.closing_calibration && (
        <section className="mt-3 rounded-lg border border-border bg-muted/20 px-4 py-2.5 text-xs flex flex-wrap items-center justify-between gap-3 print-avoid-break">
          <div>
            <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground mr-2">
              Est. Closing Value (Statbel Deeds):
            </span>
            <span className="font-bold tabular-nums">
              {formatEur(dossier.closing_calibration.estimated_closing_price_eur)}
            </span>
            <span className="text-muted-foreground ml-1">
              (−{dossier.closing_calibration.expected_closing_discount_pct.toFixed(1)}% vs fair asking)
            </span>
          </div>
          <div>
            <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground mr-2">
              Suggested Bid Band:
            </span>
            <span className="font-bold text-positive tabular-nums">
              {formatEur(dossier.closing_calibration.bid_range_low_eur)} –{" "}
              {formatEur(dossier.closing_calibration.bid_range_high_eur)}
            </span>
          </div>
          {dossier.closing_calibration.sector_deed_benchmark && (
            <div className="text-[11px] text-muted-foreground tabular-nums">
              Sector {dossier.closing_calibration.sector_deed_benchmark.sector} P50:{" "}
              <strong>{formatEur(dossier.closing_calibration.sector_deed_benchmark.deed_p50_latest_eur)}</strong>{" "}
              ({dossier.closing_calibration.sector_deed_benchmark.deed_transactions} deeds)
            </div>
          )}
        </section>
      )}

      {/* Market Clearing / Urgency + JEPA Photo Honesty */}
      <section className="mt-4 grid grid-cols-2 gap-3 print-avoid-break">
        <div className="rounded-lg border border-border p-3.5 text-xs space-y-1.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            Market Clearing &amp; Negotiation Signal
          </p>
          {cl ? (
            <>
              <p className="font-semibold text-sm text-foreground">{cl.label}</p>
              <p className="text-muted-foreground leading-relaxed">{cl.explanation}</p>
              <div className="grid grid-cols-3 gap-2 pt-1.5 tabular-nums text-[11px]">
                <div>
                  <span className="text-muted-foreground block">30d Option</span>
                  <strong>{Math.round(cl.p_under_option_30d * 100)}%</strong>
                </div>
                <div>
                  <span className="text-muted-foreground block">60d Price Cut</span>
                  <strong>{Math.round(cl.p_price_cut_60d * 100)}%</strong>
                </div>
                <div>
                  <span className="text-muted-foreground block">Est. Pace</span>
                  <strong>{cl.estimated_clearing_window}</strong>
                </div>
              </div>
            </>
          ) : (
            <p className="text-muted-foreground">Clearing forecast unavailable.</p>
          )}
        </div>

        <div className="rounded-lg border border-border p-3.5 text-xs space-y-1.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            Cross-Modal JEPA Photo Audit
          </p>
          {dossier.jepa.detail ? (
            <>
              <p className="font-semibold text-sm text-foreground">{dossier.jepa.detail.verdict_label}</p>
              <p className="text-muted-foreground leading-relaxed">{dossier.jepa.detail.summary}</p>
              <div className="flex gap-4 pt-1 tabular-nums text-[11px]">
                <span>
                  Δz Quality: <strong>{dossier.jepa.detail.dz_quality > 0 ? "+" : ""}{dossier.jepa.detail.dz_quality.toFixed(2)}σ</strong>
                </span>
                <span>
                  Vision Shift: <strong>{v.vision_delta_eur != null ? formatEurSigned(v.vision_delta_eur) : "—"}</strong>
                </span>
              </div>
            </>
          ) : (
            <p className="text-muted-foreground">
              Visual Surprise Δz: {dossier.jepa.dz_quality != null ? `${dossier.jepa.dz_quality.toFixed(2)}σ` : "—"}
            </p>
          )}
        </div>
      </section>

      {/* Caveats */}
      {dossier.caveats && dossier.caveats.length > 0 && (
        <section className="mt-4 rounded-lg border border-warning/40 bg-warning/8 p-3 text-xs space-y-1 print-avoid-break">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-warning">Due-Diligence Caveats</p>
          {dossier.caveats.map((c) => (
            <p key={c.code}>
              <strong>{c.label}:</strong> {c.message}
            </p>
          ))}
        </section>
      )}

      {/* PAGE 2: Nearest Comparables + Structure & Energy */}
      <section className="mt-6 print-break-before">
        <h2 className="font-display text-lg font-bold pb-1.5 border-b border-border">
          Nearest Ghent Comparables ({compRows.length})
        </h2>
        {compRows.length > 0 ? (
          <table className="w-full text-[11px] mt-2 border-collapse tabular-nums">
            <thead>
              <tr className="border-b border-border text-left text-muted-foreground">
                <th className="py-1.5 pr-2">Listing ID</th>
                <th className="py-1.5 pr-2 text-right">Asking</th>
                <th className="py-1.5 pr-2 text-right">Area</th>
                <th className="py-1.5 pr-2 text-right">€/m²</th>
                <th className="py-1.5 pr-2 text-right">Beds</th>
                <th className="py-1.5 pr-2">EPC</th>
                <th className="py-1.5">Condition</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {compRows.slice(0, 8).map((c, idx) => {
                const priceEur = c.price_eur ?? Math.round(c.price_k * 1000);
                const psm = c.price_per_sqm ?? (c.livable_area > 0 ? Math.round(priceEur / c.livable_area) : null);
                return (
                  <tr key={`${c.property_id ?? idx}-${c.price_k}`}>
                    <td className="py-1.5 pr-2 font-medium">{c.property_id ? `#${c.property_id}` : `Comp ${idx + 1}`}</td>
                    <td className="py-1.5 pr-2 text-right font-semibold">{formatEur(priceEur)}</td>
                    <td className="py-1.5 pr-2 text-right">{c.livable_area ? `${Math.round(c.livable_area)} m²` : "—"}</td>
                    <td className="py-1.5 pr-2 text-right">{psm ? formatPsm(psm) : "—"}</td>
                    <td className="py-1.5 pr-2 text-right">{c.bedrooms ?? "—"}</td>
                    <td className="py-1.5 pr-2">{c.energy_label || "—"}</td>
                    <td className="py-1.5">{c.condition ? formatCondition(c.condition) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        ) : (
          <p className="text-xs text-muted-foreground mt-2">No comparables available.</p>
        )}
      </section>

      {/* Micro-Location, Legal & Building Scorecard */}
      <section className="mt-6 grid grid-cols-2 gap-4 text-xs print-avoid-break">
        <div className="rounded-lg border border-border p-3.5 space-y-1.5">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
            Structure &amp; Energy Compliance
          </h3>
          <dl className="grid grid-cols-2 gap-y-1 tabular-nums">
            <dt className="text-muted-foreground">Type / Subtype</dt>
            <dd className="text-right font-medium">{(s.property_subtype || s.property_type || "—").replace(/_/g, " ")}</dd>
            <dt className="text-muted-foreground">Condition / Year</dt>
            <dd className="text-right font-medium">
              {s.building_condition ? formatCondition(s.building_condition) : "—"}
              {s.year_built ? ` · ${s.year_built}` : ""}
            </dd>
            <dt className="text-muted-foreground">Livable / Plot</dt>
            <dd className="text-right font-medium">
              {s.livable_area ? `${Math.round(s.livable_area)} m²` : "—"} / {s.property_size ? `${Math.round(s.property_size)} m²` : "—"}
            </dd>
            <dt className="text-muted-foreground">Bedrooms / Bathrooms</dt>
            <dd className="text-right font-medium">{s.bedrooms ?? "—"} / {s.bathrooms ?? "—"}</dd>
            <dt className="text-muted-foreground">EPC Label / Primary</dt>
            <dd className="text-right font-medium">
              {e.energy_label || "—"}{e.primary_energy_consumption != null ? ` (${Math.round(e.primary_energy_consumption)} kWh/m²)` : ""}
            </dd>
            <dt className="text-muted-foreground">Renovation Obligation</dt>
            <dd className="text-right font-medium">{e.renovation_obligation ? "Yes (EPC E/F)" : "No"}</dd>
            <dt className="text-muted-foreground">Electricity / Asbestos</dt>
            <dd className="text-right font-medium">
              {e.electrical_cert || "—"} / {e.asbestos_cert || "—"}
            </dd>
            <dt className="text-muted-foreground">Garden / Terrace</dt>
            <dd className="text-right font-medium">
              {s.garden_surface != null ? `${Math.round(s.garden_surface)} m²` : "—"} / {s.terrace_surface != null ? `${Math.round(s.terrace_surface)} m²` : "—"}
            </dd>
          </dl>
        </div>

        <div className="rounded-lg border border-border p-3.5 space-y-1.5">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
            Micro-Location, GRB &amp; Legal Scorecard
          </h3>
          <dl className="grid grid-cols-2 gap-y-1 tabular-nums">
            <dt className="text-muted-foreground">Mobiscore</dt>
            <dd className="text-right font-medium">{env.mobiscore != null ? `${env.mobiscore.toFixed(1)} / 10` : "—"}</dd>
            <dt className="text-muted-foreground">Watertoets (P / G)</dt>
            <dd className="text-right font-medium">{e.p_score || "—"} / {e.g_score || "—"}</dd>
            <dt className="text-muted-foreground">Road Noise / NO₂</dt>
            <dd className="text-right font-medium">
              {env.noise_road_db != null ? `${env.noise_road_db.toFixed(0)} dB` : "—"} / {env.no2_ugm3 != null ? `${env.no2_ugm3.toFixed(1)} µg/m³` : "—"}
            </dd>
            <dt className="text-muted-foreground">Heritage / Protected</dt>
            <dd className="text-right font-medium">{yesNo(env.is_protected_monument || env.in_protected_townscape)}</dd>
            <dt className="text-muted-foreground">GRB Footprint / Parcel</dt>
            <dd className="text-right font-medium">
              {env.grb_footprint ? `${Math.round(env.grb_footprint)} m²` : "—"} / {env.grb_parcel_area ? `${Math.round(env.grb_parcel_area)} m²` : "—"}
            </dd>
            <dt className="text-muted-foreground">Facade × Depth / Aspect</dt>
            <dd className="text-right font-medium">
              {env.grb_facade_width_m != null ? `${env.grb_facade_width_m.toFixed(1)}m` : "—"} ×{" "}
              {env.grb_parcel_depth_m != null ? `${env.grb_parcel_depth_m.toFixed(1)}m` : "—"}
              {env.grb_garden_orientation ? ` · ${env.grb_garden_orientation}` : ""}
            </dd>
            <dt className="text-muted-foreground">Gewestplan / OVAM Soil</dt>
            <dd className="text-right font-medium truncate">
              {(env.gewestplan_zone || "—").replace(/_/g, " ")} /{" "}
              {env.ovam_soil_status === "remediation_required"
                ? "Remediation"
                : env.ovam_soil_status === "investigation_needed"
                  ? "Study needed"
                  : env.ovam_soil_status === "clean_tested"
                    ? "Clean"
                    : env.ovam_soil_status === "contamination_no_action"
                      ? "No action"
                      : "No record"}
            </dd>
            <dt className="text-muted-foreground">Nearest Tram / Rail</dt>
            <dd className="text-right font-medium">{fmtMeters(env.dist_tram_m)} / {fmtMeters(env.dist_rail_station_m)}</dd>
            <dt className="text-muted-foreground">Nearest Park / School</dt>
            <dd className="text-right font-medium">{fmtMeters(env.dist_park_m)} / {fmtMeters(env.dist_school_m)}</dd>
            <dt className="text-muted-foreground">LEZ / Autovrij</dt>
            <dd className="text-right font-medium">{yesNo(env.in_lez)} / {yesNo(env.in_autovrij)}</dd>
          </dl>
        </div>
      </section>

      {/* Listing & Parcel Relist History */}
      <section className="mt-6 print-avoid-break">
        <h2 className="font-display text-lg font-bold pb-1.5 border-b border-border">
          Listing History &amp; Seller Context
        </h2>
        <div className="grid grid-cols-3 gap-3 mt-2 text-xs tabular-nums">
          <div>
            <span className="text-muted-foreground block">Seller</span>
            <strong>{av.agency || (av.seller_class === "private" ? "Private seller (FSBO)" : av.seller_type || "—")}</strong>
          </div>
          <div>
            <span className="text-muted-foreground block">First → Last Seen</span>
            <strong>{av.first_seen || "—"} → {av.last_seen || "—"}</strong>
          </div>
          <div>
            <span className="text-muted-foreground block">Tracked Stay / Cuts</span>
            <strong>
              {av.listing_duration_days != null ? `${av.listing_duration_days}d` : "—"}
              {av.had_price_cut && av.price_cut_eur ? ` · Cut −${formatEurCompact(av.price_cut_eur)}` : ""}
            </strong>
          </div>
        </div>

        {av.timeline && av.timeline.episodes.length > 1 && !av.timeline.is_quarantined && (
          <div className="mt-3">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-warning mb-1">
              Cross-Listing Parcel Relist Timeline ({av.timeline.total_episodes} episodes · {av.timeline.total_pids} IDs)
            </p>
            <table className="w-full text-[11px] border-collapse tabular-nums">
              <thead>
                <tr className="border-b border-border text-left text-muted-foreground">
                  <th className="py-1 pr-2">Listing ID</th>
                  <th className="py-1 pr-2">Window</th>
                  <th className="py-1 pr-2">Agency</th>
                  <th className="py-1 pr-2 text-right">Duration</th>
                  <th className="py-1 text-right">Price</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/50">
                {av.timeline.episodes.map((ep, idx) => (
                  <tr key={`${ep.property_id}-${idx}`}>
                    <td className="py-1 pr-2 font-medium">#{ep.property_id}{ep.is_current ? " (current)" : ""}</td>
                    <td className="py-1 pr-2">{ep.first_seen} → {ep.last_seen}</td>
                    <td className="py-1 pr-2">{ep.agency || ep.seller_type || "Private / Unknown"}</td>
                    <td className="py-1 pr-2 text-right">{ep.duration_days}d</td>
                    <td className="py-1 text-right font-semibold">
                      {ep.initial_price && ep.latest_price && ep.initial_price !== ep.latest_price
                        ? `${formatEurCompact(ep.initial_price)} → ${formatEurCompact(ep.latest_price)}`
                        : ep.latest_price
                          ? formatEur(ep.latest_price)
                          : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <footer className="mt-8 pt-3 border-t border-border text-[10px] text-muted-foreground flex justify-between">
        <span>Ghent Real Estate Intelligence · For informational due diligence only (not a formal VLABEL appraisal)</span>
        <span>Source: Immoweb + Flemish Open Data + Statbel · {generatedOn}</span>
      </footer>
    </div>
  );
}
