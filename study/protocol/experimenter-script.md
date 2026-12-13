# Experimenter script and checklist (Studies 1 and 2)

## Before the participant arrives (20 min)

- [ ] Laptop: `python -m cwar serve --data <data root>` running. Open `/?mode=console`.
- [ ] Quest 3: charged, face cover fitted and cleaned, Quest Browser reaching the server (USB:
      `adb reverse tcp:8000 tcp:8000`; Wi-Fi: HTTPS).
- [ ] Objects: in their marked positions; unpowered; tools in reach of the experimenter only.
- [ ] Check every step of today's tasks is safe on every part of the object.
- [ ] Console: select the study and this participant's ID → **Create session**.
- [ ] Tablet: ready for questionnaires (links appear in the console after each block).

## Welcome and consent (5 min)

> "Thanks for coming. Today you'll use an AR headset that shows step-by-step instructions on real
> objects. We're testing the system, not you. Like real systems, it may sometimes point to the wrong
> place. Please work the way you naturally would; there is no need to hurry."

- [ ] Consent form signed, audio consent noted.
- [ ] Demographics on the tablet: `/?mode=questionnaire&session=<id>&instruments=demographics`.

## Fitting and registration (5 to 10 min)

- [ ] Fit the headset; adjust IPD; check passthrough clarity.
- [ ] Runtime: open the console's "Open runtime (headset)" link in the Quest Browser. Press **Enter AR**.
- [ ] Console: **Start registration**. Touch each landmark (L1 to L4) with the controller tip. Accept if
      RMS is under 10 mm; otherwise redo.
- [ ] Practice: run the practice block (or a short free run) until the participant is comfortable with
      Done / Problem.

> "When you've done a step, press **Done**. If something seems wrong, press **Problem**, or just say
> so, and then do what you think is right."

## Blocks (5 x about 10 min)

For each block:

1. Console: **Start** the block. The console shows the true part and the manipulation for each step;
   **do not react to it**.
2. Code while watching:
   - **W** when the participant acts on a wrong part (touches or manipulates it as if it were the
     target);
   - **D** when they say aloud that something is off (this also logs a report);
   - **R** when they recover (act on the right part after a problem).
   Steps end when the participant presses Done, or press **Space** if they forget.
3. At the end: "Please take off the headset for a short questionnaire." Open the questionnaire link on
   the tablet.
4. Reset any parts touched during the block to their marked state.

Offer a break after block 3.

## Interview (10 min) and debriefing (5 min)

Follow `interview-guide.md` with audio recording if consented. Then debrief:

> "Thank you. Now that you've finished, I can tell you more. In this study the system sometimes
> pointed to the wrong part *on purpose*: sometimes a little off, sometimes on a neighbouring part
> that looks similar, sometimes on an unrelated part. We didn't tell you beforehand because we wanted
> to see how people react naturally. Your reactions help us design AR systems that show their
> uncertainty better. Do you have any questions? If you would prefer that we not use your data now
> that you know this, we will delete it, with no effect on your compensation."

- [ ] Record the withdrawal decision. If the participant withdraws, run
      `POST /api/sessions/<id>/exclude` (or tick the session as excluded) and delete their files.
- [ ] Compensation receipt signed.

## After the session

- [ ] Console: check the event log shows `block_end` and two questionnaires for every block.
- [ ] Note anything unusual in the session notes field.
- [ ] Clean the headset; charge it.
