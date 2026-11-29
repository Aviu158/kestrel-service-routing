# Memo to Ritu Deshpande, Head of D2C Operations

**From:** Engineering & Analytics  
**Subject:** Proposed Shadow Pilot & Conditional Replacement of the Routing Bot — Decision, Numbers, Rupees & Next Week's Plan  

---

## 1. The Decision
**Run a 1-week controlled shadow pilot next week. If the pilot meets agreed operational and routing-quality criteria, proceed with switching off the Rs 3.2 lakh/year routing bot, subject to the vendor's contractual notice and renewal terms.**

The proposed replacement is our local routing service (requiring no paid third-party AI/API fees), paired with a one-question clarification workflow for the ~15% of requests that receive low-confidence predictions.

*Important pushback on the brief:* The CRM field `team_label` was **100% identical** to the old bot's initial routing decision, not the final resolution. Using the actual resolution log (`final_team`), we found the old bot was only **77.2% accurate** overall (and dropped to **74.2% in June 2026**). Training on `team_label` would have copied its mistakes; instead, we trained on where tickets were actually resolved.

---

## 2. The Number
- **95.1% accuracy** on the **85.1%** of incoming requests in the confident tier (`>= 0.50` confidence), validated on April–June 2026 tickets.
- **84.6% accuracy** across **all** tickets when forced to assign a team without clarification, compared with **76.7%** for the old bot on the same quarter.
- **Why not 90%+ on 100% of tickets?** Approximately **15% of requests** are low-confidence / vague callback notes (*"sir help"*, *"call me about my purifier"*). Accuracy on this group was **24.9%** when forced to predict without clarification. One targeted clarification question is intended to reduce blind guessing; its impact on routing accuracy and customer response rates will be measured during the pilot.
- **Billing queue issue:** Across **626 historical requests** containing incidental payment mentions (*"paid by UPI/card"*), the old bot routed **83.9%** to Billing, even though only **1 of 626** belonged there. On the latest quarter's corresponding subset (`n = 127`), model accuracy was **85.0%**, compared with **3.9%** for the old bot.

---

## 3. The Rupees
Under Ops Policy §4 (Rs 305 per transfer + Rs 260 per extra customer contact):
- **Historical direct annualised cost exposure:** **~Rs 12.75 lakh/year**, comprising **Rs 9.55 lakh/year** in observed transfer fees (`3,902` transfers × Rs 305 over 14.95 months = Rs 11.90 lakh) plus the **Rs 3.20 lakh/year** vendor licence.
- **Additional-contact scenario (assumption, not directly measured):** Up to **~Rs 5.16 lakh/year** (`2,471` historical misroutes × Rs 260 over 14.95 months = Rs 6.42 lakh), assuming each misrouted ticket generated one extra customer contact (`resolution_log.csv` tracks `transfers`, not `extra_contact_count`).
- **Direct licence cost potentially avoidable:** **Rs 3.20 lakh/year**, conditional on successful pilot replacement and contractual exit terms.
- **Replacement operating fees:** Local inference requires **no paid third-party AI/API fees** (standard internal hosting/maintenance costs have not been separately quantified).
- **Transfer & extra-contact savings:** Not yet established; actual reductions will be measured directly during the shadow pilot and controlled rollout.

---

## 4. What You Should Do Next Week
*(Assuming authorised access to live CRM tickets under Ops Policy §10.)*
1. **Monday–Wednesday — Shadow Run:** Run the new router alongside the current queue without changing agent workflows, and spot-check 50 routed tickets with Meenal's team leads.
2. **Thursday — Clarification Workflow:** Test the one-question prompt for low-confidence requests and record customer responses, completion rates, and resulting routing accuracy.
3. **Friday — Review & Staffing Check:** Compare routing decisions against actual resolutions, review transfer counts and failure cases, and review team staffing alongside actual resolved volumes, handle time, and backlog (the old bot over-assigned **Repairs** `+595`, **Filters & Consumables** `+392`, and **Billing** `+338`, while under-assigning **Installs & Demo** `-411`, **Returns & Replacement** `-365`, and **Warranty Claims** `-339`).
4. **Decision Gate:** Proceed with vendor cancellation **only** if the pilot meets agreed quality and operational criteria and contractual notice/renewal terms permit; otherwise extend the pilot and address identified gaps.
