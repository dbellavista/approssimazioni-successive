# The December 2026 Data-Breach "Wave": One Supplier, Many Emails

*Briefing date: 2026-12-16 (sources current to about 09:00 CET)*

## Summary

In the week to December 16, 2026, a run of companies told customers their data had been taken: Mondo Convenienza in Italy, Ryanair, Changi Airport, Barnes & Noble and a string of Finnish, Australian and New Zealand retailers. It reads like one wave, but there is no single attack. Most of the notices trace back to a **supplier** that holds customer data for many brands: the reviews and loyalty platform **Yotpo**, and the payment processor **Apexx**. In almost every case the data taken is **names, contact details and order or booking details, not payment cards or passwords**. On its own that sounds harmless. In bulk, just before Christmas, it is the raw material for credible phishing ("your order", "your refund", "your flight change"). Changi is the exception: passport details for about 1.7 million passengers.

## Background: Why One Breach Becomes Many Notices

An online shop rarely runs everything itself. Reviews, loyalty points, payments and customer support are often run by specialised platforms, and each of them keeps a copy of the shop's customer data. When one of those platforms is breached, every client brand has to notify its own customers, each on its own schedule. One intrusion produces N notices spread over several days. That is what makes it look like a wave.

## What Each Company Says

### Mondo Convenienza (Italy)

- **Claimed:** an unauthorised access to "una delle nostre piattaforme" on **November 29, 2026**, "con la copia di dati relativi agli ordini dei clienti". The company says it learnt of it on **December 5**. ANSA reported the customer notice on **December 15**.
- **Data:** first and last names, phone numbers, email addresses and order details. The company says it "non ha avuto accesso ai dati delle carte di pagamento, né alle eventuali password o credenziali di accesso all'area utente".
- **Response:** it informed the Italian data protection authority (Garante) and the police. It warns that the data could be used "per tentativi di phishing o di truffa (via e-mail, telefono o SMS) anche mirati".
- **Unknown:** which platform it was (its own or a supplier's), how many customers are affected, and who did it.

### Yotpo (supplier: reviews, loyalty, referrals)

- **Timeline:** on **December 10**, Yotpo told its business clients that "an unauthorized third party has claimed to gain access to Yotpo data from an internal system". On **December 13**, it confirmed that a third party "gained unauthorized access to certain internal data systems and downloaded data from them". On **December 14**, it said the access had been contained. Some clients had already received messages from the attacker.
- **Data:** shopper names, emails, order and product details, sometimes phone numbers, and for some brands postal addresses. Brands say payment details and passwords were not included.
- **Brands that notified customers (as of Dec 16):** Barnes & Noble and Paper Source (US), Lumene, Suomalainen Kirjakauppa, Ruohonjuuri and Novita (Finland), KMD Brands (Kathmandu, Rip Curl, Oboz), Purebaby, Antler and Sportscraft (Australia), among others.
- **Unknown:** nobody has claimed responsibility. No confirmed Italian brand so far.

### Ryanair via Apexx (supplier: payments)

- **Claimed:** on **December 11**, Ryanair said "approximately 500,000 Ryanair passengers" were affected by unauthorised access to the database of Apexx, its payment-services provider, "around December 3, 2026".
- **Data:** "names, contact details and booking reference numbers, but no payment information". Ryanair says its own IT systems were not affected. It has notified the data protection authorities and locked online changes to the bookings involved.
- **Why booking references matter:** with a surname, a booking reference often opens an airline's "manage booking" page. That makes fake "flight change" and "refund" messages more convincing.
- **Reported but not checked here:** other airlines using the same supplier (Jet2, Wizz Air).

### Changi Airport (Singapore)

- **Claimed:** Changi Airport Group found an intrusion in "one of the group's cloud computing environments, which hosts support systems" on **December 6**, and disclosed it four days later, on **December 10**. Data tied to flight bookings, including the "passport information of about 1.7 million passengers, has been exfiltrated". Card and bank details were not affected, and critical airport systems were not reached.
- **Unknown:** how the attackers got in, which booking period and which passengers are affected.

## The Bigger Picture

- **Woolworths (Australia, Dec 4):** access to the Everyday Rewards loyalty database of **up to 14 million** records. That is the size of the database, not a confirmed victim count. A sample posted on a forum has not been verified by the company.
- **The Economist (Graphic detail, Dec 15, 2026)** counted more than 1,500 cyber-attacks reported in news coverage in November 2026, up 64% on October and seven times November 2025. The paper itself warns that media coverage is only a rough guide.
- **Italy's national cybersecurity agency (ACN, Nov 26, 2026)** reports campaigns run by several autonomous AI agents at once, chaining minor vulnerabilities and compromising many systems in a few hours. Its advice: patch internet-facing systems at once, cut off what cannot be secured, limit privileges, watch data transfers.

## What Has Been Checked

- Dates, data types and quotes for Mondo Convenienza, Yotpo, Ryanair/Apexx and Changi were checked against the articles listed below on December 16, 2026.
- **Not checked:** Jet2 and Wizz Air figures, the incident-response firm hired by Yotpo, the number of Yotpo clients, and the Woolworths count.

## What Remains Open

- **How many people:** Mondo Convenienza and Yotpo have given no totals. More Yotpo client notices are likely.
- **Who did it:** no group has claimed Yotpo, Apexx, Changi or Mondo Convenienza.
- **Disclosure speed:** Mondo Convenienza wrote to customers 16 days after the access and 10 after discovery. Under GDPR the 72-hour deadline for notifying the authority runs from discovery, and the company has not said when it notified the Garante.

## Practical Takeaway

- Treat any SMS, email or call about "your order", "a refund" or "a flight change" as suspect. Open the shop's or airline's site or app yourself rather than following a link.
- Passwords were not taken in these cases. Change yours only if you reuse it elsewhere.
- If you flew through Changi, watch for misuse of your passport details (new accounts, SIM cards).

## Sources

- ANSA, *Attacco hacker a Mondo Convenienza, acquisiti dati sugli ordini dei clienti* (Dec 15, 2026): <https://www.ansa.it/sito/notizie/cronaca/2026/12/15/attacco-hacker-a-mondo-convenienza-acquisiti-dati-su-ordini-clienti_7b595bd2-bc2d-40da-b41a-debbfa9f5913.html>
- Calcalist, Yotpo breach (Dec 15, 2026): <https://www.calcalistech.com/ctechnews/article/esivr5cyu>
- SmartCompany, *Yotpo breach exposes customer data for Rip Curl, Purebaby, Antler and more* (Dec 16, 2026): <https://www.smartcompany.com.au/information-technology/yotpo-breach-exposes-customer-data-for-rip-curl-purebaby-antler-and-more/>
- TechRadar, *Barnes and Noble confirms data breach* (Dec 15, 2026): <https://www.techradar.com/pro/security/barnes-and-noble-confirms-data-breach-us-bookseller-giant-says-customer-info-was-exposed>
- Security Affairs, *Ryanair confirms 500,000 passengers exposed in breach at payment firm Apexx* (Dec 11, 2026): <https://securityaffairs.com/205313/data-breach/ryanair-confirms-500000-passengers-exposed-in-breach-at-payment-firm-apexx.html>
- The Next Web, Changi Airport hack (Dec 10, 2026): <https://thenextweb.com/news/changi-airport-hack-passport-data-1-7-million-passengers>
- Hackread, Changi Airport breach (Dec 14, 2026): <https://hackread.com/singapore-changi-airport-breach-passport-data-stolen/>
- BleepingComputer, Woolworths data breach: <https://bleepingcomputer.com/news/security/woolworths-discloses-data-breach-affecting-14-million-australians>
- The Economist, *Cyber-attacks surged in "Black October". November was blacker* (Dec 15, 2026): <https://www.economist.com/graphic-detail/2026/12/15/cyber-attacks-surged-in-black-october-november-was-blacker>
- Il Sole 24 Ore, *Cybercrimine, l'allarme dell'Acn: attacchi hacker con l'Intelligenza artificiale autonoma* (Nov 26, 2026): <https://www.ilsole24ore.com/art/cybercrimine-l-allarme-dell-acn-attacchi-hacker-l-intelligenza-artificiale-autonoma-AJteJkSC>
