# Databron: IBM Telco Customer Churn

- Exacte publieke CSV: [IBM GitHub: data/Telco-Customer-Churn.csv](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).
- [IBM-documentatie over de Telco-sample en churn](https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn). IBM beschrijft een fictieve telecomoperator; churn geeft aan of de klant in de voorbije maand vertrok. De documentatie beschrijft ook een uitgebreidere Cognos-sample; wij gebruiken uitsluitend de hierboven gelinkte 21-kolommen-CSV.
- Op 7 december 2026 is de Git-blobhash bij IBM vergeleken met de lokale CSV: beide `3de7a612d1609f25f21a455bda77948729369002`. De lokale SHA-256 is `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. De bestanden hebben dezelfde inhoud volgens de Git-blobhash.
- 7.043 rijen, 21 kolommen; één rij per klant-ID. 1.869 geregistreerde opzeggers.
- De historische indexdatum, kalenderperiode, steekproeftrekking, meetmomenten van kenmerken en toekomstige horizon zijn niet gegeven. De beschikbaarheid van alle kenmerken vóór opzegging is niet aantoonbaar. Geen bewijs van representativiteit voor een hedendaagse Belgische operator.
- De gebruikte CSV specificeert geen valuta. €64,76 is een hypothetische scenarioaanname gebaseerd op het afgeronde gemiddelde bronbedrag over de volledige sampleset; geen valutaomrekening en geen werkelijke Belgische prijs. Deze vaste aanname is behouden voor vergelijkbaarheid.
- De [IBM-codepatroonrepository](https://github.com/IBM/telco-customer-churn-on-icp4d) vermeldt Apache-2.0 voor het codepatroon. Een afzonderlijke licentie/verklaring voor de specifieke dataset is niet vastgesteld; geen verdergaande gebruiksrechten worden geclaimd. Verifieer de toepasselijke voorwaarden vóór ander gebruik of distributie.

## Data dictionary

| Kolom(men) | Betekenis / gebruik |
|---|---|
| customerID | Klantsleutel; nooit modelfeature, alleen voor identificatie |
| Churn | Yes = historisch vertrek in de laatste maand; No = niet geregistreerd als vertrokken; target 1/0 |
| gender, SeniorCitizen, Partner, Dependents | Demografische kenmerken; onderzocht, uitgesloten uit gekozen model |
| tenure | Aantal maanden klant (0 tot 72 in deze sample) |
| MonthlyCharges, TotalCharges | Maand- en cumulatief bronbedrag; valuta niet in CSV |
| PhoneService, MultipleLines | Telefoondienst en meerdere lijnen |
| InternetService | DSL, glasvezel, of geen internetdienst |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport | Internetgerelateerde diensten |
| StreamingTV, StreamingMovies | Streamingdiensten |
| Contract | Maandcontract, eenjarig of tweejarig contract |
| PaperlessBilling, PaymentMethod | Facturatievorm en betaalmethode |

De 11 lege TotalCharges bij tenure=0 worden volgens een vaste inhoudelijke aanname 0 (nog niet gefactureerd). Geen geschatte datasetparameter of gebruik van het label. Identieke featureprofielen met verschillende klant-ID's zijn niet per se duplicaten. Zie notebook voor de berekende kwaliteitscontroles.
