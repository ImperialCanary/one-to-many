# IRB protocol draft: Semantic anchoring errors in AR guidance

**Status:** draft for the lab's review. Transfer the content into the Georgia Tech IRB submission
system and its current templates; section names below follow the usual protocol structure, not GT's
exact form. Bracketed items need decisions.

## 1. Title and personnel

*Confidently Wrong: How People Detect and Recover from Semantic Anchoring Errors in Augmented-Reality
Guidance*

- PI: Yalong Yang, School of Interactive Computing.
- Key personnel: [student name], Alex Yang.

## 2. Purpose

AR guidance systems increasingly place instructions on objects they have never seen by matching parts
with vision foundation models. These models fail differently from traditional tracking. Instead of
drifting a few centimetres, they can confidently place an instruction on a *plausible but wrong* part,
such as the left pedal instead of the right. This research examines three questions:

1. How people notice and recover from such errors compared with positional offsets (Study 1).
2. Which ways of displaying the system's uncertainty help people catch errors, and what they cost when
   the system is right (Study 2).
3. How short formative sessions shape the authoring tool (formative sessions).

## 3. Procedures

### Formative sessions (n = 6 to 8, about 45 min)

Participants author short AR instructions for a physical object on three surfaces: a 3D capture of the
object on a laptop or in a VR headset, a single photo of the object, and the physical object seen
through a Meta Quest 3 in passthrough mode. The software logs authoring actions and timings. A short
interview follows; audio is recorded with consent.

### Study 1 (n = 20, about 75 min) and Study 2 (n = 20 to 30, about 85 min)

1. Consent and a demographics questionnaire (5 min).
2. Headset fitting and a practice task on a practice object (10 min).
3. Five blocks of 8 to 12 guided steps on everyday objects: a bicycle, a small coffee machine or
   desktop 3D printer, and flat-pack or hinged furniture. Examples are "squeeze the left brake lever"
   and "loosen the upper hinge screw". Instructions appear as labels in the Quest 3 passthrough view.
   After each block, the participant removes the headset and completes two short questionnaires on a
   tablet: NASA-TLX workload and a 12-item trust-in-automation scale (about 3 min).
4. A short semi-structured interview (10 min, audio recorded with consent) and debriefing (5 min).

During the blocks the software logs head and hand positions, the timing of steps and button presses,
and the experimenter's codes of observed actions (for example "acted on the wrong part"). No video of
the participant is recorded. [If the lab wants an over-the-shoulder video of the hands for coding,
add it here and to the consent form.]

## 4. Incomplete disclosure and debriefing

On some steps the software deliberately shows an instruction on the wrong part or slightly offset
from it. Participants are told at consent that "the AR system may sometimes point to the wrong place,
as real systems do". They are not told that errors are introduced deliberately, at which rates, or on
which steps, because that knowledge would change the detection and trust behaviour under study.

- **Justification.** The research questions concern natural reliance on AR guidance (cf. Zhang, Yan
  and Suzuki 2025, who report near-unconditional trust). Full disclosure would make the measurements
  invalid. The deception is minimal: it concerns only the source of system errors, causes no harm, and
  affects nothing outside the session.
- **Debriefing.** Immediately after the interview the experimenter explains that the errors were
  introduced on purpose, why, and what was measured, and answers questions. Participants may withdraw
  their data at that point without penalty. See the debriefing script in `experimenter-script.md`.

## 5. Participants

- **Inclusion.** Adults aged 18 or over, with normal or corrected-to-normal vision (contact lenses or
  glasses that fit under the headset), able to stand and handle the objects.
- **Exclusion.**
  - A history of epilepsy or seizures, or severe motion sickness in VR.
  - Conditions Meta's health and safety warnings advise against.
  - Prior participation in another study of this project, since knowledge of injected errors carries
    over.
- **Recruitment.** Campus mailing lists, posters and the SONA pool [confirm]. Recruitment text is in
  the appendix [to write].
- **Compensation.** [USD 15 per hour / course credit]. Prorated if the participant withdraws.

## 6. Risks and mitigations

| risk | likelihood | mitigation |
|---|---|---|
| Discomfort, eye strain or cybersickness from the headset | low (passthrough, standing, short blocks) | headset off between blocks; breaks on request; stop at any sign of discomfort |
| Minor physical injury during object tasks (pinched fingers, tools) | low | **every step must be safe on every part it could be shown on**: objects unpowered, no hot surfaces or liquids, no sharp tools, low-torque adjustments only; the experimenter stays within reach |
| Hygiene of a shared headset | low | disposable face covers, wipe-down between participants |
| Loss of confidentiality | low | pseudonymous IDs, see section 7 |
| Mild distress at noticing errors or at the debriefing | low | neutral framing ("we are testing the system, not you"); debriefing explains the design |

## 7. Data

- **Collected.** Questionnaire responses; event logs (timestamps, head and hand positions, button
  presses, experimenter codes); interview audio.
- **Identifiers.** Participants are identified by a pseudonymous ID (P01, P02, ...). The link between
  names and IDs is kept only on the consent forms, stored separately and locked.
- **Audio.** Recordings are transcribed, and the audio is deleted after transcription and verification.
- **Storage and retention.** Data are stored on [lab server / GT-approved storage] with access limited
  to study personnel, and retained for [N] years per GT policy.
- **Sharing.** Released datasets contain only pseudonymous logs and questionnaire data, never audio or
  names, and only if participants agree on the consent form.

## 8. Consent

Written informed consent before any procedure (see `consent-form-draft.md`). Participants may stop at
any time without penalty.

## 9. Benefits

None directly. Society may benefit from safer AR guidance systems.

## 10. Study materials

- Consent form: `consent-form-draft.md`.
- Questionnaires: served by the apparatus (`python -m cwar serve`, `/api/instruments`): NASA-TLX, the
  Jian et al. trust checklist, demographics, post-study.
- Interview guide: `interview-guide.md`.
- Experimenter script and debriefing: `experimenter-script.md`.
