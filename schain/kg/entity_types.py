"""Cheap conservative type plausibility; no model-name blacklist or web knowledge."""
from __future__ import annotations

import re

from ..names import normalization_key, strip_accents

# Branded alphanumeric model identifiers: BMW i7 / iX3, Rivian R1S.
_MODEL_CODE = re.compile(r"^[A-Za-z][\w&.-]*(?:\s+[A-Za-z][\w&.-]*){0,3}\s+[A-Za-z]{1,3}\d{1,3}[A-Za-z]{0,2}$")
_MODEL_WORD = re.compile(r"\bmodel\s+[A-Za-z0-9-]+$", re.I)
_FACILITY_WORDS = re.compile(r"\b(?:plant|factory|facility|campus|smelter|refinery|warehouse)\b", re.I)


_PLACES = """
Afghanistan|Albania|Algeria|Andorra|Angola|Argentina|Armenia|Australia|Austria|Azerbaijan|Bahrain|
Bangladesh|Belarus|Belgium|Benin|Bhutan|Bolivia|Bosnia and Herzegovina|Botswana|Brazil|Brunei|Bulgaria|
Burkina Faso|Burundi|Cambodia|Cameroon|Canada|Central African Republic|Chad|Chile|China|
Peoples Republic of China|PRC|Mainland China|Colombia|Congo|Democratic Republic of the Congo|
Democratic Republic of Congo|DR Congo|DRC|Costa Rica|Croatia|Cuba|Cyprus|Czech Republic|Czechia|Denmark|
Djibouti|Dominican Republic|Ecuador|Egypt|El Salvador|Eritrea|Estonia|Eswatini|Ethiopia|Finland|France|
Gabon|Gambia|Georgia|Germany|Ghana|Greece|Guatemala|Guinea|Guyana|Haiti|Honduras|Hong Kong|Hungary|
Iceland|India|Indonesia|Iran|Iraq|Ireland|Israel|Italy|Ivory Coast|Jamaica|Japan|Jordan|Kazakhstan|Kenya|
Kosovo|Kuwait|Kyrgyzstan|Laos|Latvia|Lebanon|Lesotho|Liberia|Libya|Liechtenstein|Lithuania|Luxembourg|
Macau|Madagascar|Malawi|Malaysia|Mali|Malta|Mauritania|Mauritius|Mexico|Moldova|Monaco|Mongolia|
Montenegro|Morocco|Mozambique|Myanmar|Namibia|Nepal|Netherlands|Holland|New Caledonia|New Zealand|
Nicaragua|Niger|Nigeria|North Korea|North Macedonia|Norway|Oman|Pakistan|Palestine|Panama|
Papua New Guinea|Paraguay|Peru|Philippines|Poland|Portugal|Puerto Rico|Qatar|Romania|Russia|
Russian Federation|Rwanda|Saudi Arabia|Senegal|Serbia|Sierra Leone|Singapore|Slovakia|Slovenia|Somalia|
South Africa|South Korea|Republic of Korea|Korea|South Sudan|Spain|Sri Lanka|Sudan|Suriname|Sweden|
Switzerland|Syria|Taiwan|Tajikistan|Tanzania|Thailand|Togo|Trinidad and Tobago|Tunisia|Turkey|Turkiye|
Turkmenistan|Uganda|Ukraine|United Arab Emirates|UAE|United Kingdom|Great Britain|Britain|England|
Scotland|Wales|Northern Ireland|UK|United States|United States of America|US|USA|America|Uruguay|
Uzbekistan|Venezuela|Vietnam|Viet Nam|Yemen|Zambia|Zimbabwe|
Antigua and Barbuda|Bahamas|Barbados|Belize|Burma|Cabo Verde|Cape Verde|Comoros|Cote dIvoire|
Dominica|East Timor|Timor Leste|Equatorial Guinea|Fiji|Greenland|Grenada|Guinea Bissau|Kiribati|
Kingdom of Saudi Arabia|Maldives|Marshall Islands|Micronesia|Nauru|Palau|Republic of China|
Republic of the Congo|Saint Lucia|Samoa|San Marino|Sao Tome and Principe|Seychelles|Slovak Republic|
Solomon Islands|Swaziland|Tonga|Tuvalu|Vanuatu|Vatican City|Bosnia|
Africa|Asia|Southeast Asia|Europe|Eastern Europe|Western Europe|European Union|EU|North America|
South America|Latin America|Central America|Middle East|Oceania
"""
_PLACE_KEYS = frozenset(
    normalization_key(name) for name in _PLACES.replace("\n", "").split("|") if name.strip())


def is_country_or_region(name: str) -> bool:
    """True when the whole name is a country or world region: "China", not "China Mobile".

    Judged on the letters alone, so that a legal form keeps a company a company
    ("Canada Inc" is not Canada).
    """
    text = re.sub(r"[.\u2019']", "", strip_accents(name or "")).casefold()
    text = " ".join(re.sub(r"[^\w\s]", " ", text).split())
    return text.removeprefix("the ") in _PLACE_KEYS


def company_type_hint(name: str) -> tuple[str | None, str | None]:
    """Return a safe repair, or an uncertain Company reason to reject downstream.

    Only names with explicit model structure are repaired. Facilities have no
    general-purpose ontology type; reject their Company role rather than invent one.
    The same holds for a country ("Germany supplies parts to BMW" names no supplier).
    """
    name = " ".join((name or "").split()).strip()
    if _MODEL_CODE.fullmatch(name) or (_MODEL_WORD.search(name) and len(name.split()) >= 3):
        return "Product", "branded_model_structure"
    if _FACILITY_WORDS.search(normalization_key(name)):
        return None, "facility_not_company"
    if is_country_or_region(name):
        return None, "country_not_company"
    return None, None
