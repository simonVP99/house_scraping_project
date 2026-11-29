import { useState, useEffect, useRef } from "react";
import { useSearchParams } from "react-router-dom";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { useFormPrediction } from "../hooks/usePrediction";
import { useNeighbourhoods } from "../hooks/useNeighbourhoods";
import { api } from "../services/api";
import PredictionResultCard from "./PredictionResult";
import FeatureForm from "./FeatureForm";
import type { PredictionResult } from "../types/prediction";

interface FormValues {
  address: string;
  property_type: string;
  property_subtype: string;
  livable_area: string;
  number_of_bedrooms: string;
  number_of_bathrooms: string;
  year_built: string;
  building_condition: string;
  energy_label: string;
  price: string;
  property_size: string;
  has_garden: boolean;
  garden_surface: string;
  has_terrace: boolean;
  terrace_surface: string;
  parking_indoor: string;
  parking_outdoor: string;
  description: string;
  latitude: string;
  longitude: string;
  postal_code: string;
  city: string;
  street: string;
  house_number: string;
  neighbourhood: string;
}

const INITIAL: FormValues = {
  address: "",
  property_type: "",
  property_subtype: "",
  livable_area: "",
  number_of_bedrooms: "",
  number_of_bathrooms: "",
  year_built: "",
  building_condition: "",
  energy_label: "",
  price: "",
  property_size: "",
  has_garden: false,
  garden_surface: "",
  has_terrace: false,
  terrace_surface: "",
  parking_indoor: "",
  parking_outdoor: "",
  description: "",
  latitude: "",
  longitude: "",
  postal_code: "",
  city: "",
  street: "",
  house_number: "",
  neighbourhood: "",
};

const QUICK_EXAMPLES: { label: string; values: FormValues }[] = [
  {
    label: "1930s Townhouse · Stationsbuurt Noord (145 m², EPC C)",
    values: {
      ...INITIAL,
      address: "Kortrijksesteenweg 100, 9000 Gent",
      property_type: "HOUSE",
      property_subtype: "TOWN_HOUSE",
      livable_area: "145",
      number_of_bedrooms: "3",
      number_of_bathrooms: "1",
      year_built: "1935",
      building_condition: "GOOD",
      energy_label: "C",
      price: "425000",
      has_garden: true,
      garden_surface: "45",
      latitude: "51.0365",
      longitude: "3.7138",
      postal_code: "9000",
      city: "Gent",
      street: "Kortrijksesteenweg",
      house_number: "100",
      neighbourhood: "Stationsbuurt_Noord",
    },
  },
  {
    label: "Fixer-upper Rowhouse · Dampoort (130 m², EPC F)",
    values: {
      ...INITIAL,
      address: "Antwerpsesteenweg 45, 9040 Gent",
      property_type: "HOUSE",
      property_subtype: "HOUSE",
      livable_area: "130",
      number_of_bedrooms: "3",
      number_of_bathrooms: "1",
      year_built: "1920",
      building_condition: "TO_RENOVATE",
      energy_label: "F",
      price: "285000",
      latitude: "51.0574",
      longitude: "3.7445",
      postal_code: "9040",
      city: "Gent",
      street: "Antwerpsesteenweg",
      house_number: "45",
      neighbourhood: "Dampoort",
    },
  },
  {
    label: "Modern 2-Bed Flat · Stationsbuurt Zuid (92 m², EPC B)",
    values: {
      ...INITIAL,
      address: "Koningin Maria Hendrikaplein 12, 9000 Gent",
      property_type: "APARTMENT",
      property_subtype: "APARTMENT",
      livable_area: "92",
      number_of_bedrooms: "2",
      number_of_bathrooms: "1",
      year_built: "2014",
      building_condition: "AS_NEW",
      energy_label: "B",
      price: "365000",
      has_terrace: true,
      terrace_surface: "12",
      latitude: "51.0358",
      longitude: "3.7107",
      postal_code: "9000",
      city: "Gent",
      street: "Koningin Maria Hendrikaplein",
      house_number: "12",
      neighbourhood: "Stationsbuurt_Zuid",
    },
  },
];

export default function ManualEntry() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [form, setForm] = useState<FormValues>({ ...INITIAL });
  const [showMoreDetails, setShowMoreDetails] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [baselineResult, setBaselineResult] = useState<PredictionResult | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [geocodeStatus, setGeocodeStatus] = useState<"idle" | "loading" | "done" | "error">("idle");
  const [geocodeDisplay, setGeocodeDisplay] = useState<string | null>(null);
  const mutation = useFormPrediction();
  const { data: neighbourhoods } = useNeighbourhoods();
  const autoRanRef = useRef(false);

  const set = <K extends keyof FormValues>(key: K, val: FormValues[K]) => {
    setForm((prev) => ({ ...prev, [key]: val }));
    setValidationError(null);
  };

  const geocodeAddress = async (addr: string): Promise<Partial<FormValues> | null> => {
    setGeocodeStatus("loading");
    setGeocodeDisplay(null);
    try {
      const geo = await api.geocode(addr.trim());
      const patch: Partial<FormValues> = {
        latitude: String(geo.latitude),
        longitude: String(geo.longitude),
        postal_code: geo.postal_code || "",
        city: geo.city || "",
        street: geo.street || "",
        house_number: geo.house_number || "",
        neighbourhood: geo.neighbourhood || "",
      };
      setForm((prev) => ({ ...prev, ...patch }));
      setGeocodeDisplay(geo.display_name);
      setGeocodeStatus("done");
      return patch;
    } catch (e) {
      setGeocodeStatus("error");
      setValidationError(e instanceof Error ? e.message : "Geocoding failed");
      return null;
    }
  };

  const handleGeocode = async () => {
    if (!form.address.trim()) {
      setValidationError("Enter an address to look up, or pick a neighbourhood below");
      return;
    }
    await geocodeAddress(form.address);
  };

  const buildPayload = (f: FormValues): Record<string, unknown> | null => {
    if (!f.property_type) {
      setValidationError("Property type is required");
      return null;
    }
    const area = Number(f.livable_area);
    if (!area || area <= 0) {
      setValidationError("Livable area is required");
      return null;
    }
    if (!f.latitude && !f.postal_code && !f.neighbourhood) {
      setValidationError("Enter an address or pick a Ghent neighbourhood");
      return null;
    }
    const data: Record<string, unknown> = {
      property_type: f.property_type,
      livable_area: area,
    };
    if (f.property_subtype) data.property_subtype = f.property_subtype;
    if (f.number_of_bedrooms) data.number_of_bedrooms = Number(f.number_of_bedrooms);
    if (f.number_of_bathrooms) data.number_of_bathrooms = Number(f.number_of_bathrooms);
    if (f.year_built) data.year_built = Number(f.year_built);
    if (f.building_condition) data.building_condition = f.building_condition;
    if (f.energy_label) data.energy_label = f.energy_label;
    if (f.price) data.price = Number(f.price);
    if (f.property_size) data.property_size = Number(f.property_size);
    if (f.has_garden) data.has_garden = true;
    if (f.garden_surface) {
      data.garden_surface = Number(f.garden_surface);
      data.has_garden = true;
    }
    if (f.has_terrace) data.has_terrace = true;
    if (f.terrace_surface) {
      data.terrace_surface = Number(f.terrace_surface);
      data.has_terrace = true;
    }
    if (f.parking_indoor) data.parking_indoor = Number(f.parking_indoor);
    if (f.parking_outdoor) data.parking_outdoor = Number(f.parking_outdoor);
    if (f.description.trim()) data.description = f.description.trim();
    if (f.latitude) data.latitude = Number(f.latitude);
    if (f.longitude) data.longitude = Number(f.longitude);
    if (f.postal_code) data.postal_code = f.postal_code;
    if (f.city) data.city = f.city;
    if (f.street) data.street = f.street;
    if (f.house_number) data.house_number = f.house_number;
    if (f.neighbourhood) data.neighbourhood = f.neighbourhood;
    return data;
  };

  const syncShareParams = (f: FormValues) => {
    const next: Record<string, string> = { mode: "manual" };
    if (f.property_type) next.type = f.property_type;
    if (f.livable_area) next.area = f.livable_area;
    if (f.number_of_bedrooms) next.beds = f.number_of_bedrooms;
    if (f.year_built) next.year = f.year_built;
    if (f.building_condition) next.cond = f.building_condition;
    if (f.energy_label) next.epc = f.energy_label;
    if (f.price) next.price = f.price;
    if (f.neighbourhood) next.nbh = f.neighbourhood;
    if (f.latitude) next.lat = f.latitude;
    if (f.longitude) next.lon = f.longitude;
    if (f.address) next.addr = f.address;
    setSearchParams(next, { replace: true });
  };

  // Auto-run shared manual valuation link if query params are present
  useEffect(() => {
    if (autoRanRef.current) return;
    const type = searchParams.get("type");
    const area = searchParams.get("area");
    if (type && area) {
      autoRanRef.current = true;
      const hydrated: FormValues = {
        ...INITIAL,
        property_type: type,
        livable_area: area,
        number_of_bedrooms: searchParams.get("beds") || "",
        year_built: searchParams.get("year") || "",
        building_condition: searchParams.get("cond") || "",
        energy_label: searchParams.get("epc") || "",
        price: searchParams.get("price") || "",
        neighbourhood: searchParams.get("nbh") || "",
        latitude: searchParams.get("lat") || "",
        longitude: searchParams.get("lon") || "",
        address: searchParams.get("addr") || "",
      };
      setForm(hydrated);
      const data = buildPayload(hydrated);
      if (data) {
        mutation.mutate(data, {
          onSuccess: (res) => {
            setResult(res);
            setBaselineResult(res);
          },
        });
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    let effectiveForm = form;
    // Auto-geocode on submit if user typed an address without clicking "Look up"
    if (form.address.trim() && !form.latitude) {
      const patch = await geocodeAddress(form.address);
      if (!patch && !form.neighbourhood) return;
      if (patch) effectiveForm = { ...form, ...patch };
    }
    const data = buildPayload(effectiveForm);
    if (!data) return;
    syncShareParams(effectiveForm);
    mutation.mutate(data, {
      onSuccess: (res) => {
        setResult(res);
        setBaselineResult(res);
      },
    });
  };

  const handleExample = (ex: FormValues) => {
    setForm({ ...ex });
    setGeocodeStatus("done");
    setGeocodeDisplay(`${ex.street} ${ex.house_number}, ${ex.postal_code} ${ex.city}`);
    setValidationError(null);
    syncShareParams(ex);
    const data = buildPayload(ex);
    if (data) {
      mutation.mutate(data, {
        onSuccess: (res) => {
          setResult(res);
          setBaselineResult(res);
        },
      });
    }
  };

  const handleRepredict = (formData: Record<string, unknown>) => {
    mutation.mutate(formData, {
      onSuccess: (res) => setResult(res),
    });
  };

  const handleResetSimulation = () => {
    if (baselineResult) setResult(baselineResult);
  };

  const selectClass =
    "flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-ring";

  return (
    <div className="space-y-8">
      {/* Input card */}
      <form onSubmit={handleSubmit} className="rounded-xl border border-border bg-card p-6 space-y-5">
        {/* Quick try examples */}
        <div className="flex flex-wrap items-center gap-2 pb-3 border-b border-border/70">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground mr-1">
            Try an example:
          </span>
          {QUICK_EXAMPLES.map((ex) => (
            <button
              key={ex.label}
              type="button"
              onClick={() => handleExample(ex.values)}
              className="text-xs px-2.5 py-1 rounded-full border border-border bg-muted/40 hover:bg-muted text-foreground transition-colors cursor-pointer"
            >
              {ex.label}
            </button>
          ))}
        </div>

        {/* Location: Address lookup OR direct Neighbourhood picker */}
        <div className="grid grid-cols-1 md:grid-cols-[1fr_240px] gap-4">
          <div>
            <label htmlFor="manual-address" className="block text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-1.5">
              Exact Address (recommended for GRB & street pricing)
            </label>
            <div className="flex gap-2">
              <Input
                id="manual-address"
                placeholder="e.g. Veldstraat 10, 9000 Gent"
                value={form.address}
                onChange={(e) => {
                  setForm((prev) => ({
                    ...prev,
                    address: e.target.value,
                    latitude: "",
                    longitude: "",
                  }));
                  setGeocodeStatus("idle");
                  setGeocodeDisplay(null);
                  setValidationError(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    handleGeocode();
                  }
                }}
                className="flex-1"
              />
              <Button type="button" variant="outline" onClick={handleGeocode} disabled={geocodeStatus === "loading"}>
                {geocodeStatus === "loading" ? "Looking up..." : "Look up"}
              </Button>
            </div>
            {geocodeStatus === "done" && geocodeDisplay && (
              <p className="mt-1.5 text-xs text-positive">
                {geocodeDisplay}
                {form.neighbourhood ? ` · ${form.neighbourhood.replace(/_/g, " ")}` : ""}
              </p>
            )}
          </div>

          <div>
            <label htmlFor="manual-nbh" className="block text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-1.5">
              Or pick Neighbourhood
            </label>
            <select
              id="manual-nbh"
              value={form.neighbourhood}
              onChange={(e) => set("neighbourhood", e.target.value)}
              className={selectClass}
            >
              <option value="">Any / from address</option>
              {(neighbourhoods || [])
                .slice()
                .sort((a, b) => (a.display_name || a.name).localeCompare(b.display_name || b.name))
                .map((n) => (
                  <option key={n.name} value={n.name}>
                    {n.display_name || n.name}
                  </option>
                ))}
            </select>
          </div>
        </div>

        {/* Core specs */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div>
            <label htmlFor="manual-type" className="block text-xs font-medium text-muted-foreground mb-1">
              Property Type *
            </label>
            <select
              id="manual-type"
              value={form.property_type}
              onChange={(e) => set("property_type", e.target.value)}
              className={selectClass}
            >
              <option value="">Select...</option>
              <option value="HOUSE">House</option>
              <option value="APARTMENT">Apartment</option>
            </select>
          </div>
          <div>
            <label htmlFor="manual-area" className="block text-xs font-medium text-muted-foreground mb-1">
              Livable Area (m²) *
            </label>
            <Input
              id="manual-area"
              type="number"
              min={10}
              max={1500}
              placeholder="145"
              value={form.livable_area}
              onChange={(e) => set("livable_area", e.target.value)}
            />
          </div>
          <div>
            <label htmlFor="manual-asking" className="block text-xs font-medium text-muted-foreground mb-1">
              Asking Price (€)
            </label>
            <Input
              id="manual-asking"
              type="number"
              min={25000}
              step={5000}
              placeholder="385000"
              value={form.price}
              onChange={(e) => set("price", e.target.value)}
            />
          </div>
          <div>
            <label htmlFor="manual-beds" className="block text-xs font-medium text-muted-foreground mb-1">
              Bedrooms
            </label>
            <Input
              id="manual-beds"
              type="number"
              min={0}
              max={20}
              placeholder="3"
              value={form.number_of_bedrooms}
              onChange={(e) => set("number_of_bedrooms", e.target.value)}
            />
          </div>
        </div>

        {/* Condition / EPC / Year */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div>
            <label htmlFor="manual-year" className="block text-xs font-medium text-muted-foreground mb-1">
              Year Built
            </label>
            <Input
              id="manual-year"
              type="number"
              min={1700}
              max={2027}
              placeholder="1955"
              value={form.year_built}
              onChange={(e) => set("year_built", e.target.value)}
            />
          </div>
          <div>
            <label htmlFor="manual-cond" className="block text-xs font-medium text-muted-foreground mb-1">
              Condition
            </label>
            <select
              id="manual-cond"
              value={form.building_condition}
              onChange={(e) => set("building_condition", e.target.value)}
              className={selectClass}
            >
              <option value="">Unknown</option>
              <option value="AS_NEW">As new</option>
              <option value="JUST_RENOVATED">Just renovated</option>
              <option value="GOOD">Good</option>
              <option value="TO_BE_DONE_UP">To refresh</option>
              <option value="TO_RENOVATE">To renovate</option>
              <option value="TO_RESTORE">To restore</option>
            </select>
          </div>
          <div>
            <label htmlFor="manual-epc" className="block text-xs font-medium text-muted-foreground mb-1">
              Energy Label (EPC)
            </label>
            <select
              id="manual-epc"
              value={form.energy_label}
              onChange={(e) => set("energy_label", e.target.value)}
              className={selectClass}
            >
              <option value="">Unknown</option>
              {["A++", "A+", "A", "B", "C", "D", "E", "F", "G"].map((l) => (
                <option key={l} value={l}>{l}</option>
              ))}
            </select>
          </div>
        </div>

        {/* Optional High-Impact Details Toggle */}
        <div className="pt-1">
          <button
            type="button"
            onClick={() => setShowMoreDetails((v) => !v)}
            className="text-xs font-medium text-primary hover:underline cursor-pointer"
          >
            {showMoreDetails ? "▾ Hide extra details" : "▸ Add garden, plot, parking, subtype or description (improves accuracy)"}
          </button>

          {showMoreDetails && (
            <div className="mt-3 pt-3 border-t border-border/70 space-y-4">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div>
                  <label htmlFor="manual-subtype" className="block text-xs font-medium text-muted-foreground mb-1">
                    Subtype
                  </label>
                  <select
                    id="manual-subtype"
                    value={form.property_subtype}
                    onChange={(e) => set("property_subtype", e.target.value)}
                    className={selectClass}
                  >
                    <option value="">Default</option>
                    <option value="HOUSE">Row / House</option>
                    <option value="TOWN_HOUSE">Townhouse</option>
                    <option value="VILLA">Villa</option>
                    <option value="MANOR_HOUSE">Manor house</option>
                    <option value="APARTMENT">Apartment</option>
                    <option value="DUPLEX">Duplex</option>
                    <option value="PENTHOUSE">Penthouse</option>
                    <option value="GROUND_FLOOR">Ground floor</option>
                    <option value="FLAT_STUDIO">Studio</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="manual-plot" className="block text-xs font-medium text-muted-foreground mb-1">
                    Plot Size (m²)
                  </label>
                  <Input
                    id="manual-plot"
                    type="number"
                    min={0}
                    placeholder="210"
                    value={form.property_size}
                    onChange={(e) => set("property_size", e.target.value)}
                  />
                </div>
                <div>
                  <label htmlFor="manual-baths" className="block text-xs font-medium text-muted-foreground mb-1">
                    Bathrooms
                  </label>
                  <Input
                    id="manual-baths"
                    type="number"
                    min={0}
                    max={10}
                    placeholder="1"
                    value={form.number_of_bathrooms}
                    onChange={(e) => set("number_of_bathrooms", e.target.value)}
                  />
                </div>
                <div>
                  <label htmlFor="manual-parking" className="block text-xs font-medium text-muted-foreground mb-1">
                    Indoor Parking / Garage
                  </label>
                  <Input
                    id="manual-parking"
                    type="number"
                    min={0}
                    max={10}
                    placeholder="0"
                    value={form.parking_indoor}
                    onChange={(e) => set("parking_indoor", e.target.value)}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 items-end">
                <label className="inline-flex items-center gap-2 text-xs h-9 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={form.has_garden}
                    onChange={(e) => set("has_garden", e.target.checked)}
                    className="rounded border-input accent-[var(--color-primary)]"
                  />
                  <span>Has garden</span>
                </label>
                <div>
                  <label htmlFor="manual-garden-m2" className="block text-xs font-medium text-muted-foreground mb-1">
                    Garden Area (m²)
                  </label>
                  <Input
                    id="manual-garden-m2"
                    type="number"
                    min={0}
                    placeholder="60"
                    value={form.garden_surface}
                    onChange={(e) => set("garden_surface", e.target.value)}
                  />
                </div>
                <label className="inline-flex items-center gap-2 text-xs h-9 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={form.has_terrace}
                    onChange={(e) => set("has_terrace", e.target.checked)}
                    className="rounded border-input accent-[var(--color-primary)]"
                  />
                  <span>Has terrace</span>
                </label>
                <div>
                  <label htmlFor="manual-terrace-m2" className="block text-xs font-medium text-muted-foreground mb-1">
                    Terrace Area (m²)
                  </label>
                  <Input
                    id="manual-terrace-m2"
                    type="number"
                    min={0}
                    placeholder="18"
                    value={form.terrace_surface}
                    onChange={(e) => set("terrace_surface", e.target.value)}
                  />
                </div>
              </div>

              <div>
                <label htmlFor="manual-desc" className="block text-xs font-medium text-muted-foreground mb-1">
                  Optional Listing Description (Dutch/English — unlocks TF-IDF / E5 text pricing signal)
                </label>
                <textarea
                  id="manual-desc"
                  rows={2}
                  placeholder="Paste listing description if you have one (e.g. from Zimmo, Realo, or a broker email)…"
                  value={form.description}
                  onChange={(e) => set("description", e.target.value)}
                  className="w-full rounded-md border border-input bg-background px-3 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-ring"
                />
              </div>
            </div>
          )}
        </div>

        {validationError && <p className="text-sm text-negative" role="alert">{validationError}</p>}
        {mutation.error && <p className="text-sm text-negative" role="alert">{mutation.error.message}</p>}

        <div className="flex items-center justify-between pt-2">
          <p className="text-xs text-muted-foreground">
            Agency-blind Phase-7 Lean-5 valuation · calibrated 80% / 90% conformal range
          </p>
          <Button type="submit" disabled={mutation.isPending || geocodeStatus === "loading"}>
            {mutation.isPending ? "Valuing..." : "Predict Fair Value"}
          </Button>
        </div>
      </form>

      {/* Results */}
      {result && (
        <div className="space-y-6">
          <PredictionResultCard
            data={result}
            baseFormData={baselineResult?.form_data ?? result.form_data}
            basePrediction={baselineResult?.prediction.predicted_price ?? result.prediction.predicted_price}
            onSimulate={handleRepredict}
            onResetSimulation={handleResetSimulation}
            isSimulating={mutation.isPending}
          />
          <div className="rounded-xl border border-border bg-card p-5">
            <FeatureForm
              formData={result.form_data}
              onRepredict={handleRepredict}
              isPending={mutation.isPending}
            />
          </div>
        </div>
      )}
    </div>
  );
}
