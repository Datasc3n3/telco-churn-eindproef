# Telco Churn: klantverloop en retentie

Eindproef Data Scientist | Wassima Aouriaghel | Syntra AB

## Over het project

Dit project onderzoekt klantverloop bij een telecomoperator. Ik vergelijk Logistic Regression en Random Forest om klanten met historisch geregistreerde churn te herkennen. Vervolgens onderzoek ik of een selectie op basis van modelscores geschikt is voor een fictieve retentiecampagne.

Het onderzoek volgt de CRISP-DM-methodologie. Het [notebook](eindproef.ipynb) bevat de volledige data-analyse, preprocessing, modeltraining, evaluatie, financiële businesscase, ethische aandachtspunten, methodologische beperkingen en conclusie.

## Dataset

De publieke IBM Telco Customer Churn-dataset bevat gegevens van 7.043 klanten van een fictieve telecomoperator. De bron, variabelen en gebruiksvoorwaarden staan in [data/BRON.md](data/BRON.md).

## Bestandsstructuur

| Bestand of map | Functie |
|---|---|
| [eindproef.ipynb](eindproef.ipynb) | Volledig onderzoek |
| [churn_verdieping.py](churn_verdieping.py) | Datavoorbereiding, modeltraining en evaluatie |
| [business_analyse.py](business_analyse.py) | Functies voor de financiële analyse |
| [predict.py](predict.py) | Prototype voor het scoren van klantgegevens |
| [data/](data/) | Dataset en broninformatie |
| [verdieping/](verdieping/) | Gegenereerde resultaten en runmanifest |
| [tests/](tests/) | Automatische tests |
| [verifieer_resultaten.py](verifieer_resultaten.py) | Controle van de berekende resultaten |
| [requirements.txt](requirements.txt) | Benodigde Python-pakketten |

## Installatie en uitvoering

Getest met Python 3.12.16. Open een terminal in de hoofdmap van het project.

Maak een virtuele omgeving aan:

```bash
python -m venv .venv
```

Activeer de omgeving met `source .venv/bin/activate` (Linux/macOS) of `.\.venv\Scripts\Activate.ps1` (Windows PowerShell). Gebruik `python3` als `python` niet beschikbaar is.

Installeer de pakketten:

```bash
python -m pip install -r requirements.txt
```

Train het model, voer de tests uit en open het notebook:

```bash
python churn_verdieping.py
python -m unittest discover -s tests -v
jupyter notebook eindproef.ipynb
```

De training kan enkele minuten duren en genereert de CSV-bestanden, het runmanifest en `verdieping/model.joblib`. Het modelbestand is niet meegeleverd. Het notebook traint automatisch als het model ontbreekt of de opgeslagen run niet meer overeenkomt. Een nieuwe training overschrijft de gegenereerde bestanden.

## Demo

Na de training kan het prototype worden uitgevoerd met:

```bash
python predict.py data/Telco-Customer-Churn.csv --output scores.csv
```

Dit is een demonstratie van de invoer en uitvoer, geen aanvullende modelvalidatie.
