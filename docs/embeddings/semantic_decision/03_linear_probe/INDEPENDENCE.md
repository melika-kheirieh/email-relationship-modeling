# embedding-v3 confirmation independence audit

Manual mechanism-level review against v1 prototype/development/final and
v2 prototype / threshold_dev / model_screen.

Performed **before** any v3 classifier output or confirmation encode.

Classes used: `CLEARLY_INDEPENDENT` or `RELATED_BUT_ACCEPTABLE` only.
No `QUESTIONABLE` or `LEAKED` family remains.

English roots only. 25 families (CF01–CF10, CF12–CF26; no CF11).

| Family | Class | Note |
|---|---|---|
| CF01_request_direct_board_pack | CLEARLY_INDEPENDENT | Board-pack deadline is not the v1 registry-upload or v2 SPA/cashflow/completion-statement requests. |
| CF02_request_indirect_inspection_slot | RELATED_BUT_ACCEPTABLE | Same speech-act type as PF02/MS02 (indirect request) but inspection-slot facts, not insurer, registry, or cashflow. |
| CF03_request_permission_to_file | CLEARLY_INDEPENDENT | Permission-to-file is not present as a v1/v2 request form. |
| CF04_approval_issue_redline | RELATED_BUT_ACCEPTABLE | Approval speech act like PF04/V2P06/MS03, but redline-issuance facts, not sign-off, go-ahead-in-abstract, or retention release. |
| CF05_approval_expert_fee_cap | RELATED_BUT_ACCEPTABLE | Not FD03 budget-cap conditional approval. Here the sender authorises instructing a third-party expert. |
| CF06_fyi_hearing_room_change | RELATED_BUT_ACCEPTABLE | Deliberate FYI like PF06/DV07/MS04, but courtroom number, not relocation, filing window, or completion date. |
| CF07_fyi_dataroom_password_rotated | CLEARLY_INDEPENDENT | Password rotation is not a v1/v2 FYI mechanism. |
| CF08_apology_missed_call | RELATED_BUT_ACCEPTABLE | Fault-apology type like PF07, but a missed call, not a missed exhibit, wrong client code, or reception wait. |
| CF09_apology_unsigned_annex | CLEARLY_INDEPENDENT | Unsigned annex is not FD17 missed undertaking or V2P07 missed exhibit. |
| CF10_complaint_unanswered_privilege_log | RELATED_BUT_ACCEPTABLE | Recipient service complaint like PF08/MS09, but privilege-log delay, not unreturned calls, disbursements, or omitted indemnity. |
| CF12_escalation_copy_general_counsel | RELATED_BUT_ACCEPTABLE | Audience-raise like PF09/MS10, but GC copy, not supervising partner, department head, or risk committee. |
| CF13_escalation_halt_further_drawdowns | CLEARLY_INDEPENDENT | Drawdown halt is not DV04 referral threat or FD19 final-channel warning. |
| CF14_social_congratulations_partnership | RELATED_BUT_ACCEPTABLE | Social congratulation like PF10/DV08, but partnership vote, not baby, exam, or Law Society election. |
| CF15_social_museum_evening | RELATED_BUT_ACCEPTABLE | Invitation like MS21/FD13, but museum members' evening, not supper, walk, or drinks-after-work copy. |
| CF16_multi_apology_and_request_timesheets | RELATED_BUT_ACCEPTABLE | Apology+request multi-act like DV05/MS13/FD08, but timesheet codes, not hold-request, enclosure, or recheck. |
| CF17_multi_complaint_and_escalation_access | CLEARLY_INDEPENDENT | Access-token failure plus security-lead referral is not MS10 or DV03. |
| CF18_withdrawn_request_ignore_calendar | RELATED_BUT_ACCEPTABLE | Withdrawn-ask trap like V2P05/V2D02/MS18, but calendar-slot withdrawal. |
| CF19_sympathy_not_apology_surgery | RELATED_BUT_ACCEPTABLE | Sympathy-not-apology like FD05/V2P08/MS20/V2D03, but surgery/recovery. |
| CF20_third_party_translator_criticism | RELATED_BUT_ACCEPTABLE | Third-party criticism like PF12/FD14/MS19/V2D04, but translator/glossary. |
| CF21_standing_vat_rate_not_fyi | RELATED_BUT_ACCEPTABLE | Standing-fact-not-FYI like V2P02/V2P15/V2D01, but VAT rate. |
| CF22_process_discussion_not_approval | RELATED_BUT_ACCEPTABLE | Process-not-grant like PF05/V2D05/V2P14, but procurement countersignature. |
| CF23_no_act_retainer_stands | RELATED_BUT_ACCEPTABLE | Hard no-act control like FD09/MS14, but confidentiality retainer. |
| CF24_greeting_only_first_name | RELATED_BUT_ACCEPTABLE | Empty-content control like FD10/MS15, but a first-name greeting fragment. |
| CF25_authored_request_above_quoted_rant | RELATED_BUT_ACCEPTABLE | Quote/history like FD12/MS17, but delivery-slot request above a supplier rant. |
| CF26_automated_out_of_office_ticket | RELATED_BUT_ACCEPTABLE | Automated receipt like FD11/MS16, but unattended mailbox plus ticket 88421. |

No family is an exact text copy of v1 final or v2 prototype / threshold_dev /
model_screen. Related families reuse speech-act *type* with new facts; they
are not a regression suite of individual v2 failures.
