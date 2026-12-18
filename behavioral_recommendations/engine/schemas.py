"""Request schema for the behavioral recommendation API.

Two ways to describe the child's week (they can be mixed):
* ``answers``: raw questionnaire / app data; the engine grades it.
* ``levels``: pre-graded levels per item (``green|amber|red``); these override ``answers``.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Level = Literal["green", "amber", "red"]
Language = Literal["en", "ca", "es", "da"]
Frequency5 = Literal["not_at_all", "a_little", "some", "a_lot", "very_much"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Profile(_Model):
    child_id: Optional[str] = Field(None, description="Pseudonymous id. Never sent to the LLM.")
    age: int = Field(..., ge=4, le=17, description="Child age in years (programme targets 6-14).")
    sex: Optional[Literal["female", "male", "other"]] = None
    language: Language = "en"
    answering_without_parent: bool = Field(False, description="Adolescent (12-14) answering alone -> pattern P10.")


class RiskMarkers(_Model):
    """Onboarding (visit 1) factors. They only set the baseline risk; never a recommendation topic."""

    baseline_risk: Optional[Literal["low", "medium", "high"]] = Field(None, description="Override the computed level.")
    # Early life
    rapid_infant_weight_gain: bool = False
    preterm_birth: bool = False
    abnormal_birth_weight: bool = False
    maternal_diabetes: bool = False
    maternal_smoking: bool = False
    caesarean_birth: bool = False
    not_breastfed: bool = False
    early_complementary_foods: bool = False
    # Family
    mother_bmi: Optional[float] = Field(None, ge=10, le=80)
    father_bmi: Optional[float] = Field(None, ge=10, le=80)
    # Socioeconomic
    low_parental_education: bool = False
    parental_unemployment: bool = False
    single_parent_household: bool = False
    deprived_area: bool = False


Barrier = Literal["time", "equipment", "access", "budget", "cultural_practices", "eats_at_school"]


class Constraints(_Model):
    """Filters/adapts messages. Never produces advice by itself."""

    allergies: List[str] = Field(default_factory=list, examples=[["nuts", "fish"]])
    intolerances: List[str] = Field(default_factory=list, examples=[["lactose", "gluten"]])
    dietary_choices: List[str] = Field(default_factory=list, examples=[["vegetarian", "halal"]])
    disliked_foods: List[str] = Field(default_factory=list, examples=[["broccoli", "lentils"]])
    barriers: List[Barrier] = Field(default_factory=list)
    cultural_notes: Optional[str] = Field(None, description="Free text passed to the LLM to adapt wording.")


class DietAnswers(_Model):
    eating_healthy: Optional[Literal["very_unhealthy", "somewhat_unhealthy", "neither", "somewhat_healthy", "very_healthy"]] = None
    precooked_or_takeaway_per_week: Optional[int] = Field(None, ge=0, le=21)
    main_meal_preparer: Optional[Literal["family_or_school", "ready_made_sometimes", "mainly_ready_made"]] = None
    vegetable_meal_fraction: Optional[float] = Field(None, ge=0, le=1, description="Share of photographed lunches/dinners with vegetables.")
    vegetables_only_hidden: Optional[bool] = Field(None, description="Vegetables only hidden in sauces or purees.")
    fruit_day_fraction: Optional[float] = Field(None, ge=0, le=1, description="Share of days with fresh fruit.")
    meat_meals_per_week: Optional[int] = Field(None, ge=0, le=21)
    red_or_processed_meat_most_meals: Optional[bool] = Field(None, description="Red/processed meat in most meals, or cold cuts/sausages often.")
    plate_balance: Optional[Literal["balanced", "starch_and_protein_no_vegetables", "mostly_starch"]] = None
    butter_cream_mayo_meal_fraction: Optional[float] = Field(None, ge=0, le=1)
    alone_meal_fraction: Optional[float] = Field(None, ge=0, le=1, description="Share of meals eaten alone.")
    child_involvement: Optional[Literal["regularly", "sometimes", "never"]] = None
    school_meal_fraction: Optional[float] = Field(None, ge=0, le=1, description="Share of meal photos that are school meals (P9).")


class PhysicalActivityAnswers(_Model):
    active_minutes_today: Optional[int] = Field(None, ge=0, le=1440)
    effort: Optional[Literal["light", "moderate", "vigorous"]] = None
    paq_score: Optional[float] = Field(None, ge=1, le=5)
    paq_version: Optional[Literal["C", "A"]] = Field(None, description="Defaults to PAQ-A at age >= 14, else PAQ-C.")
    school_activity: Optional[Literal["sits_or_stands", "plays_a_little", "plays_a_lot"]] = None
    after_school_active_times: Optional[int] = Field(None, ge=0, le=14)
    evening_active_times: Optional[int] = Field(None, ge=0, le=14)
    weekend_active_times: Optional[int] = Field(None, ge=0, le=14)
    inactive_days_per_week: Optional[int] = Field(None, ge=0, le=7)


class SedentaryAnswers(_Model):
    screen_hours_today: Optional[float] = Field(None, ge=0, le=24, description="Recreational screen time.")
    free_time_physical_times_per_week: Optional[int] = Field(None, ge=0, le=14, description="PAQ item 8.")


class SleepAnswers(_Model):
    sleep_hours: Optional[float] = Field(None, ge=0, le=16)
    sleep_quality: Optional[Literal["very_poor", "poor", "fair", "good", "very_good"]] = None
    restedness: Optional[Literal["not_at_all", "slightly", "moderately", "very", "extremely"]] = None


class WellBeingAnswers(_Model):
    who5_child_raw: Optional[int] = Field(None, ge=0, le=25, description="Raw WHO-5 sum (0-25); x4 = 0-100.")
    who5_child_item3: Optional[int] = Field(None, ge=0, le=5, description="'Active and vigorous' (P3).")
    who5_child_item4: Optional[int] = Field(None, ge=0, le=5, description="'Woke up fresh and rested' (cross-check, P3).")
    who5_parent_raw: Optional[int] = Field(None, ge=0, le=25)
    kidscreen_psychological_t: Optional[float] = Field(None, ge=0, le=100)
    kidscreen_distress_often: Optional[bool] = Field(None, description="Sad / felt so bad / lonely answered often or always.")
    kidscreen_autonomy_parents_t: Optional[float] = Field(None, ge=0, le=100)
    parents_never_have_time: Optional[bool] = None
    kidscreen_social_peers_t: Optional[float] = Field(None, ge=0, le=100)
    never_with_friends: Optional[bool] = None
    kidscreen_school_t: Optional[float] = Field(None, ge=0, le=100)
    family_support: Optional[Frequency5] = None
    peer_support: Optional[Frequency5] = None
    happy_with_self_low: Optional[bool] = Field(None, description="KIDSCREEN 'happy with the way you are' low -> strict body-neutral wording.")


class Answers(_Model):
    diet: DietAnswers = Field(default_factory=DietAnswers)
    physical_activity: PhysicalActivityAnswers = Field(default_factory=PhysicalActivityAnswers)
    sedentary: SedentaryAnswers = Field(default_factory=SedentaryAnswers)
    sleep: SleepAnswers = Field(default_factory=SleepAnswers)
    well_being: WellBeingAnswers = Field(default_factory=WellBeingAnswers)


class History(_Model):
    """Longitudinal context (e.g. from the trajectory API). Counts include the current week."""

    weeks_poor_sleep_quality: int = Field(0, ge=0)
    weeks_not_rested_despite_enough_sleep: int = Field(0, ge=0)
    weeks_no_family_support: int = Field(0, ge=0)
    weeks_no_peer_support: int = Field(0, ge=0)
    consecutive_red_weeks_by_area: Dict[str, int] = Field(default_factory=dict, description="area key -> consecutive red weeks.")
    recently_sent: List[str] = Field(default_factory=list, description="Recommendation ids sent recently (rotated down).")


class Options(_Model):
    use_llm: bool = True
    llm_scope: Literal["plan", "all"] = Field("plan", description="Personalise only the weekly plan, or every recommendation.")
    include_reinforcements: bool = True
    max_messages: Optional[int] = Field(None, ge=1, le=10, description="Override the risk-based weekly cadence.")


class RecommendationRequest(_Model):
    profile: Profile
    risk_markers: RiskMarkers = Field(default_factory=RiskMarkers)
    constraints: Constraints = Field(default_factory=Constraints)
    answers: Answers = Field(default_factory=Answers)
    levels: Dict[str, Level] = Field(default_factory=dict, description="Pre-graded levels by item key; override answers.")
    history: History = Field(default_factory=History)
    options: Options = Field(default_factory=Options)
