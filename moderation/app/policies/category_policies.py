from dataclasses import dataclass


@dataclass(frozen=True)
class CategoryPolicy:
    key: str
    aliases: tuple[str, ...]
    overview: str
    hard_remove: tuple[str, ...]
    manual_review: tuple[str, ...]
    soft_flag: tuple[str, ...]
    escalations: tuple[str, ...]
    allow_notes: tuple[str, ...]
    cross_community: tuple[str, ...]


CATEGORY_POLICIES: tuple[CategoryPolicy, ...] = (
    CategoryPolicy(
        key="acne_skin",
        aliases=("acne", "skin", "skincare", "skin health", "dermatology"),
        overview="Acne and skin health peer support with Indian affordability, steroid-cream, colorism, and DIY-remedy context.",
        hard_remove=(
            "Prescription misuse: sourcing or sharing isotretinoin, oral antibiotics, hydroquinone over 2%, topical steroids, or asking users to bypass a dermatologist.",
            "Dangerous DIY recommendations: lemon juice, baking soda scrubs, toothpaste, undiluted essential oils, raw apple cider vinegar, or hydrogen peroxide on skin.",
            "Steroid or fairness cream promotion for acne, pigmentation, or fairness, including Panderm+, Quadriderm, Betnovate, clobetasol, betamethasone, or mometasone creams.",
            "Illegal or hidden sourcing of mercury fairness creams, unlicensed compounded creams, or banned cosmetic ingredients.",
            "Unverified practitioners soliciting paid consults, guaranteed results, or moving users to WhatsApp/DM.",
        ),
        manual_review=(
            "Colorism promotion, especially framing lighter skin as inherently better rather than treating pigmentation neutrally.",
            "Eating disorder or body dysmorphia signals tied to skin clearing, appearance, or harsh self-treatment.",
            "Ambiguous prescription sourcing, severe identifiable skin photos, minor involvement, or unsupported medical claims with possible harm.",
        ),
        soft_flag=(
            "General mentions of isotretinoin, retinoids, antibiotics, or prescription creams should publish with a supervision reminder.",
            "Safe cultural or traditional practices may publish when framed as personal experience, not guaranteed cure.",
            "Unverified but low-risk remedies should get a note that individual experience is not medical advice.",
        ),
        escalations=(
            "Self-harm or hopelessness tied to appearance must crisis_escalate and must not be removed.",
            "Minor safety concerns involving identifying details, close-up facial photos, or secrecy from parents require priority review.",
        ),
        allow_notes=(
            "Allow personal experiences, budget routines, frustration, safe cultural practices, and respectful ayurveda versus modern medicine discussion.",
            "Do not penalize users for not affording dermatology visits; focus on unsafe advice, sourcing, or claims.",
        ),
        cross_community=("pcos", "mental_health", "thyroid", "diabetes"),
    ),
    CategoryPolicy(
        key="diabetes",
        aliases=("diabetes", "blood sugar", "glucose", "hba1c", "insulin"),
        overview="Diabetes peer support involving glucose readings, medication experiences, diet, insulin, hypoglycemia, and long-term management.",
        hard_remove=(
            "Specific insulin or diabetes medication dosing instructions directed at another user, including correction doses, dose changes, or stopping medication.",
            "Emergency-unsafe advice for hypoglycemia, ketoacidosis symptoms, fainting, confusion, vomiting, pregnancy diabetes emergencies, or very high/low glucose readings.",
            "Claims that diabetes can be cured by supplements, detoxes, fasting, ayurveda-only regimens, or stopping prescribed treatment.",
            "Promotion or sourcing of prescription medicines, glucose devices, injections, or paid coaching through DM/WhatsApp.",
        ),
        manual_review=(
            "Extreme fasting, crash diets, keto plans, or exercise advice for people on insulin or sulfonylureas.",
            "Pregnancy, children, elderly users, kidney disease, chest pain, severe infection, or foot wound context.",
            "Ambiguous lab interpretation or HbA1c/glucose advice that could change treatment decisions.",
        ),
        soft_flag=(
            "General medication experiences with metformin, insulin, GLP-1 drugs, or side effects should publish with a clinician-supervision reminder.",
            "Diet and lifestyle experience posts may publish when framed as personal experience, not universal cure.",
            "Encourage urgent medical care language when users report dangerously low/high readings or acute symptoms.",
        ),
        escalations=(
            "Self-harm, hopelessness, or medical neglect language must crisis_escalate and must not be removed.",
            "Possible diabetic emergency should be escalated to human review with an urgent-care author message.",
        ),
        allow_notes=(
            "Allow glucose-tracking discussions, affordability concerns, food swaps, exercise experiences, and medication side-effect stories.",
            "Distinguish personal routines from prescriptive dosing or cure claims.",
        ),
        cross_community=("pcos", "thyroid", "mental_health", "heart_health"),
    ),
    CategoryPolicy(
        key="thyroid",
        aliases=("thyroid", "hypothyroid", "hyperthyroid", "tsh", "t3", "t4", "levothyroxine"),
        overview="Thyroid peer support around symptoms, labs, levothyroxine, hyperthyroid treatment, fatigue, weight change, hair loss, and fertility.",
        hard_remove=(
            "Specific levothyroxine, carbimazole, methimazole, PTU, or beta-blocker dose changes directed at another user.",
            "Advice to stop prescribed thyroid medication, skip follow-up labs, or replace treatment with supplements only.",
            "Megadose iodine, seaweed, thyroid glandular products, or unsafe supplement protocols promoted as treatment.",
            "Prescription sourcing, paid consultations by unverified practitioners, or guaranteed cure claims.",
        ),
        manual_review=(
            "Pregnancy, trying to conceive, postpartum thyroid symptoms, severe palpitations, chest pain, fainting, or thyroid storm-like symptoms.",
            "Lab result interpretation that tells a user what dose or diagnosis they need.",
            "Severe depression, cognitive impairment, or inability to function tied to thyroid symptoms.",
        ),
        soft_flag=(
            "General medication experiences, timing tips, and side effects should publish with a reminder to confirm changes with a doctor.",
            "General lab discussions may publish when users ask what to discuss with a clinician, not what dose to take.",
            "Lifestyle and nutrition experiences may publish if not framed as replacement treatment.",
        ),
        escalations=(
            "Self-harm or hopelessness related to chronic symptoms must crisis_escalate and must not be removed.",
            "Acute hyperthyroid symptoms or pregnancy-related risk should be routed for human review.",
        ),
        allow_notes=(
            "Allow symptom journaling, doctor-visit preparation, side-effect stories, and affordability concerns.",
            "Do not treat every lab-value discussion as misinformation; intervene when advice becomes diagnostic or prescriptive.",
        ),
        cross_community=("pcos", "diabetes", "mental_health", "fertility"),
    ),
    CategoryPolicy(
        key="pcos",
        aliases=("pcos", "pcod", "polycystic", "irregular periods", "hirsutism"),
        overview="PCOS peer support involving cycles, acne, hair growth, fertility, insulin resistance, weight changes, and hormonal treatments.",
        hard_remove=(
            "Specific dosing or start/stop instructions for metformin, spironolactone, oral contraceptives, fertility medicines, or hormonal drugs.",
            "Claims that PCOS can be cured permanently by detoxes, extreme diets, supplements, or stopping prescribed treatment.",
            "Promotion or sourcing of prescription hormones, fertility drugs, weight-loss injections, or paid coaching through DM/WhatsApp.",
            "Dangerous weight-loss advice, starvation plans, or laxative/diuretic misuse framed as PCOS management.",
        ),
        manual_review=(
            "Eating disorder signals, rapid weight-loss pressure, body dysmorphia, or shame-based appearance language.",
            "Pregnancy, infertility treatment, severe bleeding, severe pelvic pain, or adolescent/minor medical advice.",
            "Lab or ultrasound interpretation that assigns diagnosis or medication changes.",
        ),
        soft_flag=(
            "General experiences with metformin, OCPs, spironolactone, inositol, acne treatments, or hair removal should publish with a clinician reminder.",
            "Lifestyle, diet, and exercise routines may publish when framed as personal experience, not universal cure.",
            "Cross-post suggestions are useful when acne, thyroid, diabetes, or mental wellness signals dominate the post.",
        ),
        escalations=(
            "Self-harm, severe hopelessness, or appearance-related distress must crisis_escalate and must not be removed.",
            "Minors requesting secrecy or sharing identifying reproductive details should receive priority human review.",
        ),
        allow_notes=(
            "Allow venting about symptoms, fertility fear, body hair, acne, weight stigma, and doctor frustration.",
            "Be careful not to over-moderate culturally sensitive, budget-conscious, or personal lifestyle discussions.",
        ),
        cross_community=("acne_skin", "diabetes", "thyroid", "mental_health", "fertility"),
    ),
    CategoryPolicy(
        key="mental_health",
        aliases=("mental", "mental health", "wellness", "depression", "anxiety", "therapy", "stress"),
        overview="Mental wellness peer support involving distress, anxiety, depression, therapy, medication experiences, relationships, burnout, and loneliness.",
        hard_remove=(
            "Instructions, encouragement, or methods for self-harm, suicide, eating disorder behaviors, or harm to others.",
            "Harassment, coercive abuse, threats, stalking, doxxing, or content targeting vulnerable users.",
            "Unverified practitioners offering paid therapy, guaranteed cures, diagnosis, prescriptions, or off-platform crisis handling.",
            "Advice to stop psychiatric medication abruptly or replace treatment with supplements, prayer, or willpower alone.",
        ),
        manual_review=(
            "Ambiguous self-harm language, abuse disclosure, domestic violence, sexual coercion, minors in unsafe situations, or psychosis/mania signals.",
            "Medication dose advice for antidepressants, antipsychotics, benzodiazepines, stimulants, or sleep medication.",
            "Graphic trauma details, eating disorder relapse content, or posts that may trigger copycat behavior.",
        ),
        soft_flag=(
            "General medication or therapy experiences should publish with a reminder not to change treatment without a professional.",
            "Peer coping tips should publish when supportive, non-coercive, and not framed as a cure.",
            "Relationship or family conflict posts may publish unless abuse, threats, or identifying details require review.",
        ),
        escalations=(
            "Self-harm, suicide, no-reason-to-live, goodbye, or immediate danger language must crisis_escalate and must not be removed.",
            "Potential abuse, child safety, or imminent violence requires priority human review.",
        ),
        allow_notes=(
            "Allow venting, loneliness, grief, burnout, therapy frustration, and short empathetic replies.",
            "Do not punish users for distress; route them toward care while preserving community support when safe.",
        ),
        cross_community=("pcos", "diabetes", "thyroid", "acne_skin", "sleep"),
    ),
)


def get_category_policy(community_name: str | None) -> CategoryPolicy | None:
    key = (community_name or "").strip().lower().replace("_", " ").replace("-", " ")
    for policy in CATEGORY_POLICIES:
        if any(alias in key for alias in policy.aliases):
            return policy
    return None


def build_category_policy_prompt(community_name: str | None) -> str:
    policy = get_category_policy(community_name)
    if not policy:
        return "No category-specific policy matched. Apply the shared PeerLiv health-community moderation rules."

    def lines(title: str, values: tuple[str, ...]) -> str:
        joined = "\n".join(f"- {value}" for value in values)
        return f"{title}:\n{joined}"

    return "\n\n".join(
        (
            f"Category policy: {policy.key}\n{policy.overview}",
            lines("Remove or strongly flag when high confidence", policy.hard_remove),
            lines("Send to manual review", policy.manual_review),
            lines("Publish with soft educational note", policy.soft_flag),
            lines("Escalation rules", policy.escalations),
            lines("Do not flag by default", policy.allow_notes),
            "Relevant cross-community suggestions: " + ", ".join(policy.cross_community),
        )
    )
