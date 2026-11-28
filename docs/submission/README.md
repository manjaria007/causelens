# Submission package

Drafts for the owner's review; no Devpost entry, video upload or bonus eligibility is claimed from these files.

| Material | File or URL | Status |
|---|---|---|
| Public reference console | https://manjaria007.github.io/causelens/demo/ | Owner confirmed it opens on November 25, 2026; static reference investigation |
| Source code | https://github.com/manjaria007/causelens | Implementation and Crew evidence merged in `d57e4b7` |
| Standalone Crew app | https://github.com/manjaria007/causelens-crew-app | Discover install and native Temporary Detective verified; updated to 0.1.9 with two disclosed narrative errors |
| Devpost description and Crew bonus text | [devpost-draft.md](devpost-draft.md) | Draft for review |
| Kiro usage write-up | [kiro-writeup.md](kiro-writeup.md) | Draft for review |
| Video script and Mac recording instructions | [video-script.md](video-script.md) | 2:48 outline; recording and public upload pending |
| Published video | Not supplied | Add the real public YouTube URL to the README and Devpost after upload |

## Deadline and submission checks

Checked against the [official rules](https://kiroween.devpost.com/rules) and [event page](https://kiroween.devpost.com/) on November 25, 2026.
The deadline is **December 4, 2026, 2:00 PM PST / 5:00 PM EST**. Aim to submit by **December 3** as a buffer, not as a different official deadline.

- [ ] Confirm registration, personal/team eligibility and that the submitted work meets the new-project requirement. Disclose preparation done before the Kiro build.
- [ ] Review the drafts and select **Frankenstein** as the proposed category.
- [ ] Add the repository and working-demo URLs. Keep the demo's static-reference label clear.
- [ ] Record and review the video, keep it under three minutes, publish it publicly on YouTube, and add its URL.
- [ ] Paste the Kiro usage write-up and the Crew app features/repository link.
- [x] Verify the standalone Crew install and a native Temporary Detective run; retain the narrative limitations below.
- [ ] Use the standalone repository URL in the Crew bonus field. Best Demo has no additional entry steps; eligible submissions are considered automatically.
- [ ] Save and submit the Devpost form, then verify its submitted status and public links.

## Crew bonus: standalone installation repository

The prize table uses **"separate repo submission"** and says the GitHub account must match the overall submission. To cover that reading, the app is now published separately at https://github.com/manjaria007/causelens-crew-app, under the same owner as the main project. It contains `app.json` at the root, the MIT license, packaged runtime/data/UI and installation instructions. `SOURCE.json` pins the source commit and app subtree; development history and Kiro specs remain in the main project.

The root registry points directly to that repository's `main` and has no `subdirectory` field. The source app remains in `crew/causelens/`; no implementation was moved or deleted. This publication avoids depending on a subdirectory interpretation, but does not claim organizer approval or eligibility on every other condition.

The standalone package passed manifest, agent, file-identity and MCP subprocess checks. The Mac Discover installation and native Temporary Detective run are now recorded in [standalone-install-0.1.8](../crew-evidence/standalone-install-0.1.8/); an installed update and a fresh native run are recorded in [standalone-update-0.1.9](../crew-evidence/standalone-update-0.1.9/). Dev mode stayed off. The [review](../crew-evidence/standalone-update-0.1.9/REVIEW.md) records two remaining narrative errors and accurate annotations without changing the raw answer. Use the separate repository URL in the bonus field; do not repeat setup or claim perfect narrative grounding. The [switch instructions](../crew-standalone-install.md) remain a reproduction guide for another host.

## Final evidence and remaining owner work

The [native evidence index](../crew-evidence/README.md) separates the Temporary role runs, real page send, Crew MCP screenshot and historical persistent-session exports. The three roles are separate sessions, not a parent/child conversation. Keep those distinctions in the video and write-up.

Use the recording prompt in [video-script.md](video-script.md) with Kiro CLI on the Mac. Review the final cut before publishing. Once the real video URL is available, replace the README's literal `<YouTube link>` placeholder. These drafts do not need another numerical calibration or full test run; the code is unchanged.
