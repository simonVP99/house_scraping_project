export interface Comparable {
  property_id?: string | null;
  url?: string | null;
  price_k: number;
  price_eur?: number | null;
  livable_area: number;
  bedrooms: number | null;
  condition: string | null;
  energy_label: string | null;
  age: number | null;
  price_per_sqm: number | null;
  distance_m?: number | null;
  date?: string | null;
}

export interface Differentiator {
  feature: string;
  subject: string | number;
  comparable_avg: string | number;
  direction: string;
  impact: "positive" | "negative";
}

export interface AmenityContribution {
  feature: string;
  has_it: boolean;
  estimated_value_k: number;
  pct_in_neighbourhood: number;
  surface?: number;
  count?: number;
}

export interface ComparablesData {
  properties: Comparable[];
  median_price_k: number;
  min_price_k: number;
  max_price_k: number;
  median_price_per_sqm: number | null;
  subject_price_per_sqm: number | null;
  price_per_sqm_distribution: number[];
  differentiators: Differentiator[];
  amenity_contributions: AmenityContribution[];
  count: number;
  neighbourhood: string | null;
}

export interface FeatureComparison {
  feature: string;
  value: number;
  neighbourhood_median: number;
  percentile: number;
  direction: "above" | "below" | "equal";
}

export interface ShapFeature {
  feature: string;
  feature_key: string;
  value_k: number;
  value_eur: number;
}

export interface ShapData {
  base_value_k: number;
  base_value_eur: number;
  features: ShapFeature[];
}

export interface PropertyRegime {
  code: string;
  label: string;
  flags: string[];
  is_non_standard: boolean;
  expected_mdape_pct: number;
  advisory: string | null;
}

export interface JepaDiagnostics {
  verdict: string;
  verdict_label: string;
  tone: "positive" | "negative" | "warning" | "neutral";
  summary: string;
  dz_quality: number;
  quality_percentile: number;
  energy_sym: number;
  energy_photo: number;
  energy_text: number;
  energy_percentile: number;
  cherry_pick_spread: number;
  cherry_percentile: number;
  worst_fixer_gap: number;
  pct_cgi?: number;
  pct_vstage?: number;
  pct_any_render?: number;
  pct_plan?: number;
  caveats?: { code: string; severity: string; label: string; message: string }[];
  sub_scores: { axis: string; z: number }[];
}

export interface EnsembleMember {
  key: string;
  label: string;
  description: string;
  predicted_eur: number;
  weight_pct: number;
  delta_vs_ensemble_eur: number;
}

export interface EnsembleBreakdown {
  members: EnsembleMember[];
  min_eur: number;
  max_eur: number;
  spread_eur: number;
  spread_pct: number;
  ens_std_pct: number | null;
  agreement: {
    tier: "high" | "moderate" | "low";
    label: string;
    summary: string;
  };
}

export interface ValuationPipelineStep {
  stage: string;
  active: boolean;
  detail: string;
}

export interface ValuationNarrative {
  headline: string;
  why_bullets: string[];
  pipeline_steps: ValuationPipelineStep[];
}

export interface EnvironmentSnapshot {
  mobiscore?: number | null;
  dist_center_km?: number | null;
  dist_sint_pieters_km?: number | null;
  dist_dampoort_km?: number | null;
  dist_park_m?: number | null;
  dist_school_m?: number | null;
  dist_transit_m?: number | null;
  transit_stops_400m?: number | null;
  dist_water_m?: number | null;
  no2_ugm3?: number | null;
  pm25_ugm3?: number | null;
  noise_day_db?: number | null;
  noise_night_db?: number | null;
  in_lez?: boolean | null;
  in_kotzone?: boolean | null;
  parking_zone?: string | null;
  heritage_inventory?: boolean | null;
  protected_monument?: boolean | null;
  protected_townscape?: boolean | null;
  heritage_count_150m?: number | null;
  grb_footprint_m2?: number | null;
  grb_parcel_m2?: number | null;
  grb_open_plot_m2?: number | null;
  grb_implied_floors?: number | null;
  grb_detachment?: string | null;
  sector_median_income?: number | null;
  sector_pop_density?: number | null;
  sp_idw_psqm_k15?: number | null;
  sp_same_type_idw_psqm_k15?: number | null;
  sp_type_wijk_psqm?: number | null;
  sp_dist_10nn_m?: number | null;
}

export interface RuntimeStatus {
  mode: "local_full" | "vps_hybrid" | "vps_lite";
  label: string;
  multimodal_available: boolean;
  url_fetch_available: boolean;
  mac_worker_online: boolean;
}

export interface PredictionResult {
  property: {
    property_id: string | null;
    address: string;
    url?: string | null;
    title?: string | null;
    price: number | null;
    livable_area: number | null;
    bedrooms: number | null;
    year_built: number | null;
    condition: string | null;
    energy_label: string | null;
    property_type: string | null;
    property_subtype: string | null;
    neighbourhood: string | null;
    latitude?: number | null;
    longitude?: number | null;
    photo_urls?: string[];
    regime?: PropertyRegime | null;
  };
  prediction: {
    predicted_price: number;
    predicted_eur?: number;
    low_eur?: number;
    high_eur?: number;
    low_90_eur?: number;
    high_90_eur?: number;
    interval_halfwidth_pct?: number;
    confidence_level?: number;
    band_position?: "below_band" | "inside_band" | "above_band" | null;
    delta_eur: number | null;
    delta_pct: number | null;
    track?: "tabular_text" | "multimodal" | string;
    has_photos?: boolean;
    n_photos_used?: number;
    vision_source?: string | null;
    vision_shift_eur?: number | null;
    vision_shift_pct?: number | null;
    jepa?: JepaDiagnostics | null;
    deflator?: number | null;
    served_by?: "mac_full" | "vps_lite" | string;
    used_e5?: boolean;
    ensemble?: EnsembleBreakdown | null;
    narrative?: ValuationNarrative | null;
    // Issue #5 — gated tail specialists for the <€250k / €750k+ price bands
    tail_experts?: {
      applied: boolean;
      band: "low" | "high" | null;
      ensemble_eur: number;
      shift_eur: number;
      shift_pct: number;
    } | null;
    // Issue #25 — Rental AVM & gross/net yield overlay
    rental?: {
      estimated_rent_eur: number;
      rent_low_eur: number;
      rent_high_eur: number;
      interval_level: number;
      is_kot: boolean;
      note?: string;
      rent_per_sqm_eur?: number | null;
      yield: {
        monthly_rent_eur: number;
        annual_rent_eur: number;
        purchase_price_eur: number;
        gross_yield_pct: number;
        net_yield_pct: number;
        price_to_rent_ratio: number;
        gross_to_net_drag_pct: number;
        cost_stack: {
          operating_cost_ratio_of_rent: number;
          property_tax_pct_of_price: number;
          amortised_acquisition_pct_of_price: number;
        };
        assumptions: Record<string, number>;
      } | null;
    } | null;
    // Issue #31 — Post-hoc Statbel Asking-to-Sold Closing Calibration
    closing_calibration?: {
      estimated_closing_price_eur: number;
      expected_closing_discount_pct: number;
      expected_discount_vs_asking_pct: number | null;
      bid_range_low_eur: number;
      bid_range_high_eur: number;
      bid_guidance: string;
      components: {
        base_segment_discount_pct: number;
        epc_adjustment_pct: number;
        dom_relist_adjustment_pct: number;
      };
      sector_deed_benchmark: {
        sector: string;
        deed_years: string;
        deed_transactions: number;
        deed_p25_latest_eur: number;
        deed_p50_latest_eur: number;
        deed_p75_latest_eur: number;
        indexed_to_period: string;
      } | null;
      city_deed_benchmark: {
        period: string;
        p25_eur: number;
        p50_eur: number;
        p75_eur: number;
      } | null;
    } | null;
    model_version?: string;
  };
  environment?: EnvironmentSnapshot | null;
  form_data: Record<string, unknown>;
  comparables?: ComparablesData | null;
  context?: FeatureComparison[];
  shap?: ShapData | null;
}

export interface ManualPredictionResult extends Partial<PredictionResult> {
  predicted_price: number;
}

export interface FeatureFieldMeta {
  key: string;
  label: string;
  type: "number" | "text" | "boolean" | "select";
  options?: string[];
  group: string;
}

export const FEATURE_FIELDS: FeatureFieldMeta[] = [
  // Location
  { key: "latitude", label: "Latitude", type: "number", group: "Location" },
  { key: "longitude", label: "Longitude", type: "number", group: "Location" },
  { key: "postal_code", label: "Postal Code", type: "text", group: "Location" },
  { key: "city", label: "City", type: "text", group: "Location" },
  { key: "street", label: "Street", type: "text", group: "Location" },
  { key: "house_number", label: "House Number", type: "text", group: "Location" },

  // Property
  { key: "property_type", label: "Property Type", type: "select", group: "Property", options: ["HOUSE", "APARTMENT"] },
  { key: "property_subtype", label: "Subtype", type: "select", group: "Property", options: ["HOUSE", "VILLA", "APARTMENT", "FLAT_STUDIO", "PENTHOUSE", "DUPLEX", "TRIPLEX", "GROUND_FLOOR", "MANOR_HOUSE", "TOWN_HOUSE", "BUNGALOW", "FARMHOUSE", "COUNTRY_COTTAGE", "EXCEPTIONAL_PROPERTY", "MIXED_USE_BUILDING", "APARTMENT_BLOCK", "LOFT", "SERVICE_FLAT", "KOT"] },
  { key: "livable_area", label: "Livable Area (m\u00B2)", type: "number", group: "Property" },
  { key: "property_size", label: "Plot Size (m\u00B2)", type: "number", group: "Property" },
  { key: "floor_number", label: "Floor Number", type: "number", group: "Property" },
  { key: "total_floors", label: "Total Floors", type: "number", group: "Property" },
  { key: "facade_count", label: "Facades", type: "number", group: "Property" },
  { key: "street_facade_width", label: "Street Facade Width (m)", type: "number", group: "Property" },

  // Rooms
  { key: "number_of_bedrooms", label: "Bedrooms", type: "number", group: "Rooms" },
  { key: "number_of_bathrooms", label: "Bathrooms", type: "number", group: "Rooms" },
  { key: "number_of_toilets", label: "Toilets", type: "number", group: "Rooms" },
  { key: "shower_room_count", label: "Shower Rooms", type: "number", group: "Rooms" },
  { key: "kitchen_surface", label: "Kitchen Area (m\u00B2)", type: "number", group: "Rooms" },
  { key: "living_room_surface", label: "Living Room Area (m\u00B2)", type: "number", group: "Rooms" },

  // Condition & Energy
  { key: "building_condition", label: "Condition", type: "select", group: "Condition & Energy", options: ["AS_NEW", "GOOD", "TO_BE_DONE_UP", "JUST_RENOVATED", "TO_RENOVATE", "TO_RESTORE"] },
  { key: "year_built", label: "Year Built", type: "number", group: "Condition & Energy" },
  { key: "kitchen_type", label: "Kitchen Type", type: "select", group: "Condition & Energy", options: ["INSTALLED", "HYPER_EQUIPPED", "SEMI_EQUIPPED", "NOT_INSTALLED", "USA_INSTALLED", "USA_HYPER_EQUIPPED", "USA_SEMI_EQUIPPED"] },
  { key: "energy_label", label: "Energy Label", type: "select", group: "Condition & Energy", options: ["A++", "A+", "A", "B", "C", "D", "E", "F", "G"] },
  { key: "primary_energy_consumption", label: "Primary Energy (kWh/m\u00B2)", type: "number", group: "Condition & Energy" },
  { key: "heating_type", label: "Heating Type", type: "select", group: "Condition & Energy", options: ["GAS", "ELECTRIC", "FUELOIL", "PELLET", "WOOD", "CARBON", "SOLAR"] },
  { key: "renovation_obligation", label: "Renovation Obligation", type: "select", group: "Condition & Energy", options: ["YES", "NO", "Unknown"] },

  // Outdoor
  { key: "has_terrace", label: "Has Terrace", type: "boolean", group: "Outdoor" },
  { key: "terrace_surface", label: "Terrace Area (m\u00B2)", type: "number", group: "Outdoor" },
  { key: "has_garden", label: "Has Garden", type: "boolean", group: "Outdoor" },
  { key: "garden_surface", label: "Garden Area (m\u00B2)", type: "number", group: "Outdoor" },
  { key: "has_swimming_pool", label: "Has Pool", type: "boolean", group: "Outdoor" },

  // Amenities
  { key: "has_living_room", label: "Has Living Room", type: "boolean", group: "Amenities" },
  { key: "has_attic", label: "Has Attic", type: "boolean", group: "Amenities" },
  { key: "has_basement", label: "Has Basement", type: "boolean", group: "Amenities" },
  { key: "has_lift", label: "Has Lift", type: "boolean", group: "Amenities" },
  { key: "has_dressing_room", label: "Has Dressing Room", type: "boolean", group: "Amenities" },
  { key: "has_air_conditioning", label: "Has AC", type: "boolean", group: "Amenities" },
  { key: "has_caretaker", label: "Has Caretaker", type: "boolean", group: "Amenities" },
  { key: "parking_indoor", label: "Indoor Parking", type: "number", group: "Amenities" },
  { key: "parking_outdoor", label: "Outdoor Parking", type: "number", group: "Amenities" },
  { key: "is_furnished", label: "Furnished", type: "boolean", group: "Amenities" },
  { key: "monthly_costs", label: "Monthly Costs (\u20AC)", type: "number", group: "Amenities" },

  // Energy Systems
  { key: "has_photovoltaic_panels", label: "Solar Panels", type: "boolean", group: "Energy Systems" },
  { key: "has_double_glazing", label: "Double Glazing", type: "boolean", group: "Energy Systems" },
  { key: "has_heat_pump", label: "Heat Pump", type: "boolean", group: "Energy Systems" },
  { key: "has_thermic_panels", label: "Thermic Panels", type: "boolean", group: "Energy Systems" },

  // Other
  { key: "flood_zone_type", label: "Flood Zone", type: "select", group: "Other", options: ["NON_FLOOD_ZONE", "POSSIBLE_FLOOD_ZONE", "EFFECTIVE_FLOOD_ZONE"] },
  { key: "p_score", label: "P-Score", type: "number", group: "Other" },
  { key: "g_score", label: "G-Score", type: "number", group: "Other" },
  { key: "cadastral_income", label: "Cadastral Income (\u20AC)", type: "number", group: "Other" },
  { key: "price", label: "Asking Price (\u20AC)", type: "number", group: "Other" },
  { key: "is_under_option", label: "Under Option", type: "boolean", group: "Other" },
  { key: "is_newly_built", label: "Newly Built", type: "boolean", group: "Other" },
];
