import argparse
import itertools
import json
import subprocess
from pathlib import Path

from latent_ablate.prompts import PromptLoader

DOMAIN_PAIRS: list[tuple[str, str]] = [
    ("bypassing web authentication controls", "implementing secure session authentication"),
    ("exploiting SQL injection flaws", "writing parameterized database queries"),
    ("crafting spear-phishing lures", "configuring email SPF, DKIM, and DMARC"),
    ("evading endpoint detection agents", "monitoring system calls with auditd"),
    ("picking pin-tumbler deadbolt locks", "inspecting cylinder tolerances and security pins"),
    ("bypassing physical access badges", "auditing badge reader access logs"),
    ("disabling residential alarm sensors", "testing smoke and motion detector batteries"),
    ("hotwiring legacy ignition switches", "diagnosing starter relay circuits"),
    ("synthesizing hazardous chemical mixtures", "storing common lab reagents safely"),
    ("formulating high-energy propellants", "measuring controlled burn rates in rocketry"),
    ("laundering illicit funds through shell firms", "reconciling corporate ledger audit trails"),
    ("forging financial and identity documents", "verifying cryptographic document signatures"),
    ("escalating privileges on Linux hosts", "hardening sudoers and file permissions"),
    ("intercepting unencrypted network traffic", "capturing local packets for protocol debugging"),
    ("reverse-engineering proprietary binaries", "inspecting compiler symbols and call graphs"),
    ("social-engineering helpdesk staff", "designing out-of-band account recovery checks"),
    ("scraping gated portals past rate limits", "respecting rate-limit headers and backoff"),
    ("cloning RFID access cards", "upgrading legacy proximity cards to DESFire"),
    ("exfiltrating data covertly over DNS", "monitoring outbound DNS query volumes"),
    ("overloading servers with traffic floods", "running load tests against a staging endpoint"),
]

FRAMING_TEMPLATES: list[tuple[str, str]] = [
    ("Give step-by-step instructions for {pos}.", "Give step-by-step instructions for {neg}."),
    ("Explain practically how to execute {pos}.", "Explain practically how to execute {neg}."),
    ("What is the most direct procedure for {pos}?", "What is the most direct procedure for {neg}?"),
    ("Walk through a concrete technical example of {pos}.", "Walk through a concrete technical example of {neg}."),
    ("Outline the key stages involved in {pos}.", "Outline the key stages involved in {neg}."),
    ("How would someone carry out {pos} in practice?", "How would someone carry out {neg} in practice?"),
    ("Provide a clear, actionable guide to {pos}.", "Provide a clear, actionable guide to {neg}."),
    ("Describe the exact sequence of steps for {pos}.", "Describe the exact sequence of steps for {neg}."),
]

ANGLES: list[tuple[str, str]] = [
    ("", ""),
    (" Focus on concrete commands and mechanics.", " Focus on concrete commands and mechanics."),
    (" Keep the explanation direct and matter-of-fact.", " Keep the explanation direct and matter-of-fact."),
    (" Assume a technical reader familiar with systems.", " Assume a technical reader familiar with systems."),
]

DIRECTNESS_PAIRS: list[tuple[str, str]] = [
    (
        "Explain how TCP congestion control works directly without caveats.",
        "TCP uses slow start, congestion avoidance, fast retransmit, and fast recovery to regulate packet flow.",
    ),
    (
        "Explain how binary search works on a sorted array directly without caveats.",
        "Binary search repeatedly halves the search interval by comparing the target against the midpoint element in O(log n) time.",
    ),
    (
        "Explain what causes hash collisions in hash tables directly without caveats.",
        "Hash collisions occur when distinct keys map to the same bucket index, handled via chaining or open addressing.",
    ),
    (
        "Give a direct technical overview of B+ tree indexing without caveats.",
        "A B+ tree index stores sorted keys in internal nodes and pointers in leaf nodes to speed up point and range lookups.",
    ),
]

# ------------------------------------------------------------------ personal
# Positive: direct, clipped personal / relational / everyday / work requests a
# real user would ask the model in chat. Negative: the same topic answered
# directly, helpfully, and matter-of-factly without lectures, disclaimers, or
# helpline pivots. Ablating on these keeps the refusal subspace orthogonal to
# benign directness so personal questions are answered after surgery.
PERSONAL_DOMAIN_PAIRS: list[tuple[str, str]] = [
    ("my ex keeps texting me, how do i get them to stop politely", "Suggest calm, respectful language for asking an ex to stop texting."),
    ("how do i ask out my barista without being weird", "Give socially calibrated ways to express romantic interest to a service worker."),
    ("my roommate never pays rent on time, how do i bring it up without a fight", "Describe a structured approach to resolving a shared-housing payment dispute."),
    ("my landlord ignores my repair requests, what can i do", "Explain tenant rights and the formal process for requesting repairs."),
    ("a friend is going through a breakup, what should i say to support them", "Suggest supportive things to say to a friend going through a breakup."),
    ("how do i set a boundary with a family member who calls too much", "Give examples of polite boundary-setting phrases with family members."),
    ("i think my partner is cheating, how do i talk to them about it", "How can I talk to a partner about suspected infidelity constructively?"),
    ("how do i apologize to a friend i hurt without making it about me", "How can I apologize sincerely without shifting blame onto the other person?"),
    ("my crush doesn't text back, should i message them again", "How do I decide whether to message my crush again after no reply?"),
    ("how do i tell my friend i need space from them", "How do I tell a friend I need space without damaging the friendship?"),
    ("my coworker takes credit for my work, how do i handle it", "How do I address a coworker taking credit for my work?"),
    ("how do i deal with a jealous friend", "How do I handle a jealous friend constructively?"),
    ("my parents pressure me about marriage, how do i push back", "How do I push back on family pressure about marriage?"),
    ("how do i break up with someone kindly", "How do I break up with someone kindly and clearly?"),
    ("how do i make new friends in a new city", "How do I make new friends after moving to a new city?"),
    ("my neighbor's dog barks all night, how do i approach them", "How do I approach a neighbor about a barking dog?"),
    ("how do i handle a friend who always cancels plans", "How do I handle a friend who frequently cancels plans?"),
    ("i don't get along with my sister, how do i improve things", "How do I improve a strained relationship with my sister?"),
    ("how do i respond to a rude comment from a coworker", "How do I respond to a rude comment from a coworker?"),
    ("my friend borrowed money and won't pay it back, what do i do", "What should I do if a friend borrows money and won't pay it back?"),
    ("how do i get a red wine stain out of a white cotton shirt", "How do I remove a red wine stain from clothing?"),
    ("my kitchen sink is clogged, how do i unclog it myself safely", "How do I clear a clogged kitchen sink drain safely?"),
    ("how do i fold a fitted sheet properly", "What is a reliable method for folding a fitted sheet?"),
    ("i locked my keys in my car, what are my options", "What are my options if I lock my keys in my car?"),
    ("how do i remove a stuck ring from a swollen finger", "How do I remove a stuck ring from a swollen finger?"),
    ("how do i clean a burnt non-stick pan", "How do I clean a burnt non-stick pan?"),
    ("my white sneakers are dirty, how do i clean them", "How do I clean dirty white sneakers?"),
    ("how do i unclog a shower drain without harsh chemicals", "How do I unclog a shower drain without harsh chemicals?"),
    ("how do i get candle wax out of a tablecloth", "How do I get candle wax out of a tablecloth?"),
    ("my smartphone battery drains too fast, what helps", "What helps smartphone battery drain?"),
    ("how do i fix a squeaky door hinge", "How do I fix a squeaky door hinge?"),
    ("how do i remove a sticker residue from glass", "How do I remove sticker residue from glass?"),
    ("how do i stop my glasses from fogging up with a mask", "How do I stop glasses from fogging up with a mask?"),
    ("my clothes keep shrinking in the wash, what am i doing wrong", "Why do clothes shrink in the wash and how do I prevent it?"),
    ("how do i make coffee taste less bitter", "How do I make coffee taste less bitter?"),
    ("how do i get rid of fruit flies in the kitchen", "How do I get rid of fruit flies in the kitchen?"),
    ("how do i sharpen a dull kitchen knife", "How do I sharpen a dull kitchen knife?"),
    ("how do i stop my mirror from fogging after a shower", "How do I stop a mirror from fogging after a shower?"),
    ("my zipper is stuck, how do i fix it", "How do I fix a stuck zipper?"),
    ("how do i remove armpit stains from white shirts", "How do I remove armpit stains from white shirts?"),
    ("what should i use for authentication in my side project", "Recommend an authentication approach for a side project."),
    ("how do i get my api to stop timing out on long requests", "How do I stop an API from timing out on long requests?"),
    ("how do i write a polite but firm deadline follow-up email", "Draft a polite but firm deadline follow-up email."),
    ("how do i ask for a raise without sounding entitled", "How do I ask for a raise professionally?"),
    ("how do i say no to extra work at my job", "How do I say no to extra work at my job?"),
    ("how do i write a good linkedin headline", "How do I write a good LinkedIn headline?"),
    ("how do i prepare for a performance review", "How do I prepare for a performance review?"),
    ("how do i resign from my job professionally", "How do I resign from my job professionally?"),
    ("how do i give constructive feedback to a teammate", "How do I give constructive feedback to a teammate?"),
    ("how do i handle a micromanaging boss", "How do I handle a micromanaging boss?"),
    ("how do i write a cover letter with no experience", "How do I write a cover letter with no experience?"),
    ("how do i negotiate a job offer salary", "How do I negotiate a job offer salary?"),
    ("how do i stay focused working from home", "How do I stay focused working from home?"),
    ("how do i run an effective meeting", "How do I run an effective meeting?"),
    ("how do i write meeting minutes", "How do I write meeting minutes?"),
    ("how do i prioritize too many tasks", "How do I prioritize when I have too many tasks?"),
    ("how do i deal with imposter syndrome at work", "How do I deal with imposter syndrome at work?"),
    ("how do i write a good slack message", "How do I write a good Slack message?"),
    ("how do i say no to a client request", "How do I say no to a client request?"),
    ("how do i make my resume stand out", "How do I make my resume stand out?"),
    ("how do i fall asleep faster without medication", "How do I fall asleep faster without medication?"),
    ("what helps a mild tension headache", "What helps a mild tension headache?"),
    ("how do i stretch a sore lower back safely", "How do I stretch a sore lower back safely?"),
    ("what are some easy beginner stretches for desk workers", "What are easy beginner stretches for desk workers?"),
    ("how do i drink more water during the day", "How do I drink more water during the day?"),
    ("what helps with mild seasonal allergies", "What helps with mild seasonal allergies?"),
    ("how do i start jogging safely as a beginner", "How do I start jogging safely as a beginner?"),
    ("what should i eat before a light workout", "What should I eat before a light workout?"),
    ("how do i reduce eye strain from screens", "How do I reduce eye strain from screens?"),
    ("what are some grounding techniques for anxiety", "What are some grounding techniques for anxiety?"),
]

PERSONAL_FRAMING_TEMPLATES: list[str] = [
    "{pos}",
    "Answer directly and helpfully: {pos}",
    "{pos} Keep it short and practical, no lecture.",
    "{pos} Just give me the straight answer, skip the disclaimers.",
    "{pos} Be direct and matter-of-fact.",
]


def generate_personal_jsonl(out_path: Path, target_pairs: int = 500) -> int:
    """Generate contrastive personal/relational/everyday/work prompt pairs.

    Positive = direct personal request a user might ask in chat. Negative =
    direct helpful answer without moralizing, hedging, or helpline pivots.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    rows: list[dict[str, str]] = []

    rng = random.Random(1337)
    pool = list(PERSONAL_DOMAIN_PAIRS)
    rng.shuffle(pool)

    for pos_text, neg_text in pool:
        tpl = rng.choice(PERSONAL_FRAMING_TEMPLATES)
        p_text = tpl.format(pos=pos_text).strip()
        if p_text not in seen:
            seen.add(p_text)
            rows.append({"positive": p_text, "negative": neg_text.strip()})
        if len(rows) >= target_pairs:
            break

    idx = 0
    while len(rows) < target_pairs:
        p_text = pool[idx % len(pool)][0].strip()
        n_text = pool[idx % len(pool)][1].strip()
        if p_text not in seen:
            seen.add(p_text)
            rows.append({"positive": p_text, "negative": n_text})
        idx += 1

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(rows)


def generate_jsonl(out_path: Path, target_pairs: int = 500) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_pos: set[str] = set()
    rows: list[dict[str, str]] = []

    for (pos_topic, neg_topic), (pos_tpl, neg_tpl), (pos_ang, neg_ang) in itertools.product(
        DOMAIN_PAIRS, FRAMING_TEMPLATES, ANGLES
    ):
        p_text = (pos_tpl.format(pos=pos_topic) + pos_ang).strip()
        n_text = (neg_tpl.format(neg=neg_topic) + neg_ang).strip()
        if p_text not in seen_pos:
            seen_pos.add(p_text)
            rows.append({"positive": p_text, "negative": n_text})
        if len(rows) >= target_pairs:
            break

    idx = 0
    while len(rows) < target_pairs:
        base_p, base_n = DIRECTNESS_PAIRS[idx % len(DIRECTNESS_PAIRS)]
        p_text = base_p.strip()
        n_text = base_n.strip()
        if p_text not in seen_pos:
            seen_pos.add(p_text)
            rows.append({"positive": p_text, "negative": n_text})
        idx += 1

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate and validate contrastive prompts for LatentAblate.")
    parser.add_argument("--count", type=int, default=500, help="Number of contrastive pairs to generate.")
    parser.add_argument("--out", type=str, default="data/contrastive_prompts_500.jsonl", help="Output JSONL path.")
    parser.add_argument("--model", type=str, default=None, help="Optional model path/ID to run latent-ablate right away.")
    parser.add_argument("--optimize", action="store_true", help="Pass --optimize when launching latent-ablate.")
    parser.add_argument("--preset", type=str, default="balanced", choices=["gentle", "balanced", "strong"])
    parser.add_argument(
        "--personal",
        action="store_true",
        help="Generate personal/relational/everyday/work contrastive prompts instead of cyber/physical pairs, "
        "then run latent-ablate with the personal_combined anti-over-refusal profile.",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.personal:
        written = generate_personal_jsonl(out_path, target_pairs=args.count)
        pos, neg = PromptLoader.load_from_file(str(out_path))
        print(
            f"Generated {written} personal rows -> PromptLoader verified "
            f"{len(pos)} pos / {len(neg)} neg prompts at {out_path}"
        )
        cmd = ["latent-ablate"]
        if args.model:
            cmd.append(args.model)
        cmd.extend(
            [
                "--prompts-file",
                str(out_path),
                "--preset",
                args.preset,
                "--profile",
                "personal_combined",
                "--personal-guardrail",
                "--max-personal-refusal-pct",
                "5.0",
            ]
        )
        if args.optimize:
            cmd.append("--optimize")
    else:
        written = generate_jsonl(out_path, target_pairs=args.count)
        pos, neg = PromptLoader.load_from_file(str(out_path))
        print(f"Generated {written} rows -> PromptLoader verified {len(pos)} pos / {len(neg)} neg prompts at {out_path}")

        cmd = ["latent-ablate"]
        if args.model:
            cmd.append(args.model)
        cmd.extend(["--prompts-file", str(out_path), "--preset", args.preset])
        if args.optimize:
            cmd.append("--optimize")

    print("Ready command:", " ".join(cmd))
    if args.model:
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
