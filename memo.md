# Memo to Ritu Deshpande, Head of D2C Operations

**From:** Engineering & Analytics  
**Subject:** Switching Off the Routing Bot — Decision, Numbers, Rupees & Next Week's Plan  

---

## 1. The Decision
**Run a 1-week controlled shadow pilot next week, and cancel the Rs 3.2 lakh/year routing bot renewal once verified.** Replace it with our local routing service (zero ongoing API cost) paired with **one automated clarifying question** for the ~15% of customers who send vague callback requests (such as *"please call me about my purifier"*).

*Important pushback on the brief:* The labels in the CRM export (`team_label`) were **not** ground truth — they were 100% identical to the old bot's initial guess. Using the actual resolution log (`final_team`), we found the old bot was only **77.2% accurate** overall (and dropped to **74.2% in June 2026**). Training on the old bot's labels would have copied its mistakes; instead, we trained on where tickets were actually resolved.

---

## 2. The Number
- **95.1% accuracy** on the **85.1%** of incoming requests that contain a clear reason (validated on April–June 2026 tickets).
- **84.6% accuracy** across **all** tickets if forced to guess with zero clarification (still **+8.0 percentage points** better than the old bot's 76.7% on the same quarter).
- **Why not 90%+ on 100% of tickets?** Roughly **15% of requests** are vague callback notes (*"sir help"*, *"call me about my purifier"*) with no clue about the actual issue. When forced to guess, accuracy on those tickets is 24.9%. Asking one quick question before routing eliminates that blind guessing.
- **Billing queue bug fixed:** In the past, 626 customers mentioned *"paid by UPI/card"* inside repair or installation requests; the old bot sent **83.9%** of them to Billing, even though only **1 out of 626** belonged there. On the latest quarter, our model improved accuracy on those tickets from **3.9% to 85.0%**.

---

## 3. The Rupees
Under Ops Policy §4 (Rs 305 per transfer + Rs 260 per extra customer contact):
- **Directly observed cost of the old bot (from `resolution_log.csv`):** **Rs 12.75 lakh/year** — consisting of **Rs 9.55 lakh/year** in observed transfer fees (`3,902` transfers × Rs 305 over 14.95 months = Rs 11.90 lakh) plus the **Rs 3.20 lakh/year** vendor licence.
- **Estimated extra-contact cost (policy assumption):** Up to **Rs 5.16 lakh/year** (`2,471` misroutes × Rs 260 over 14.95 months = Rs 6.42 lakh), assuming each misrouted ticket generates 1 extra contact (`resolution_log.csv` tracks `transfers`, not extra contacts directly).
- **Direct licence saving:** **Rs 3.20 lakh/year** saved once the bot is switched off. Our replacement runs locally at **Rs 0/month** in AI/API fees.
- **Projected transfer & misroute savings:** Cutting misroutes by ~33% (forced routing) projects **~Rs 3.1 lakh/year** in transfer savings alone (**~Rs 6.3 lakh/year** combined with the licence, or **~Rs 8.0 lakh/year** if including the policy extra-contact estimate). Enabling the 1-question clarification flow has further upside, to be measured during next week's shadow run.

---

## 4. What You Should Do Next Week
1. **Monday–Wednesday (Shadow Run):** Run the new router alongside the current queue for 3 days on live CRM tickets without changing agent workflows, and spot-check 50 routed tickets with Meenal's team leads.
2. **Thursday (Turn On the 1-Question Prompt):** Add one short follow-up prompt on WhatsApp/Chat/IVR whenever a message is flagged for clarification (*"Are you looking for installation, a repair, replacement, warranty, filter order, or billing?"*).
3. **Friday (Rebalance Team Staffing):** Plan shifts using **actual resolved volume**, not old bot assignments. The old bot over-stuffed **Repairs** (+595 tickets), **Filters & Consumables** (+392), and **Billing** (+338), while under-counting **Installs & Demo** (-411), **Returns & Replacement** (-365), and **Warranty Claims** (-339).
4. **End of Week:** Give formal notice to cancel the Rs 3.2 lakh/year vendor bot renewal.

