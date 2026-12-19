"""The world every task happens in: fixed data, and the tools that look it up.

Every answer is fixed, so a task's checks can be exact. Each tool is a plain async function
whose name, docstring and annotations describe it, so every framework makes its own tool of it
the same way. Several tools refuse malformed input with an error that says how to fix it, and a
handful are decoys no task needs, so a model has to pick among many.
"""

import itertools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cache
from typing import ClassVar


@dataclass(frozen=True)
class City:
    """One city's data.

    Attributes:
        id: The id the city tools take.
        celsius: Today's temperature.
        sky: Today's sky.
        aqi: The air quality index.
        sunrise: Tomorrow's sunrise, local time.
        hotel: The average hotel rate, in EUR a night.
    """

    id: str
    celsius: int
    sky: str
    aqi: int
    sunrise: str
    hotel: int


class World:
    """The data, and the tools over it.

    Attributes:
        cities: Each city's id, weather, air quality, sunrise and hotel rate.
        tickers: Each company's stock ticker.
        prices: Each ticker's share price, in USD.
        rates: Exchange rates, by currency pair.
        customers: Each customer's id and orders, by email.
        placed: When each order was placed.
        orders: Each order's items, total and status.
        shipments: Each order's tracking id, or why it has none.
        tracking: Each tracking id's status.
        policies: The refund policy of each product category.
        warehouses: Each warehouse's id and city.
        skus: Each product's SKU.
        stock: Units on hand, by warehouse and SKU.
        employees: Each employee's id, team, manager and email, by name.
        calendar: Each day's events.
        phrases: The phrases translate knows, by phrase and language.
        routes: The flights on each route, by origin and destination city id.
        fares: Each flight's fare, in USD.
        codes: The reset code each large document hides, by document id and size in characters.
    """

    cities: ClassVar[dict[str, City]] = {
        "paris": City("city_042", 18, "sunny", 38, "08:41", 210),
        "oslo": City("city_007", -4, "snowing", 12, "09:17", 180),
        "tokyo": City("city_311", 22, "cloudy", 54, "06:44", 160),
        "cairo": City("city_520", 31, "clear", 88, "06:38", 95),
        "lima": City("city_604", 16, "foggy", 41, "05:39", 120),
        "denver": City("city_118", 9, "windy", 27, "07:15", 140),
        "mumbai": City("city_733", 29, "humid", 112, "07:05", 110),
        "reykjavik": City("city_009", 2, "overcast", 8, "11:20", 230),
        "sydney": City("city_884", 25, "clear", 22, "05:40", 190),
        "nairobi": City("city_256", 21, "rainy", 45, "06:20", 85),
    }
    tickers: ClassVar[dict[str, str]] = {
        "acme": "ACME",
        "globex": "GLBX",
        "initech": "INIT",
        "umbrella": "UMBR",
        "hooli": "HOOL",
    }
    prices: ClassVar[dict[str, float]] = {
        "ACME": 142.50,
        "GLBX": 88.20,
        "INIT": 53.75,
        "UMBR": 210.10,
        "HOOL": 305.00,
    }
    rates: ClassVar[dict[tuple[str, str], float]] = {
        ("USD", "EUR"): 0.92,
        ("EUR", "USD"): 1.09,
        ("USD", "JPY"): 151.30,
        ("EUR", "JPY"): 164.40,
        ("GBP", "USD"): 1.27,
        ("USD", "GBP"): 0.79,
    }
    customers: ClassVar[dict[str, tuple[str, list[str]]]] = {
        "ana@example.com": ("CUS-101", ["ORD-0012", "ORD-0047"]),
        "ben@example.com": ("CUS-102", ["ORD-0019"]),
        "cara@example.com": ("CUS-103", ["ORD-0023", "ORD-0058"]),
        "dev@example.com": ("CUS-104", ["ORD-0031"]),
    }
    placed: ClassVar[dict[str, str]] = {
        "ORD-0012": "2026-11-02",
        "ORD-0047": "2026-12-10",
        "ORD-0019": "2026-12-14",
        "ORD-0023": "2026-11-15",
        "ORD-0058": "2026-12-12",
        "ORD-0031": "2026-12-18",
    }
    orders: ClassVar[dict[str, str]] = {
        "ORD-0012": "Items: SKU-1002 x1 (keyboard, 89.00 each). "
        "Total 89.00 USD. Status: delivered.",
        "ORD-0047": "Items: SKU-1001 x2 (headphones, 59.00 each), "
        "SKU-1004 x1 (charger, 19.00 each). Total 137.00 USD. Status: shipped.",
        "ORD-0019": "Items: SKU-1003 x3 (mouse, 25.00 each). "
        "Total 75.00 USD. Status: shipped.",
        "ORD-0023": "Items: SKU-1005 x1 (monitor, 240.00 each). "
        "Total 240.00 USD. Status: delivered.",
        "ORD-0058": "Items: SKU-1001 x1 (headphones, 59.00 each), "
        "SKU-1003 x2 (mouse, 25.00 each). Total 109.00 USD. Status: shipped.",
        "ORD-0031": "Items: SKU-1004 x4 (charger, 19.00 each). "
        "Total 76.00 USD. Status: processing.",
    }
    shipments: ClassVar[dict[str, str]] = {
        "ORD-0012": "TRK-50012",
        "ORD-0047": "TRK-50047",
        "ORD-0019": "TRK-50019",
        "ORD-0023": "TRK-50023",
        "ORD-0058": "TRK-50058",
        "ORD-0031": "No shipment yet: the order is still being packed.",
    }
    tracking: ClassVar[dict[str, str]] = {
        "TRK-50012": "Delivered on 2026-11-06.",
        "TRK-50047": "In transit with Swiftpost, arriving 2026-12-22.",
        "TRK-50019": "Out for delivery today, 2026-12-19.",
        "TRK-50023": "Delivered on 2026-11-20.",
        "TRK-50058": "Held at customs, arriving 2026-12-30.",
    }
    policies: ClassVar[dict[str, str]] = {
        "electronics": "Refunds within 30 days, unopened only.",
        "clothing": "Refunds within 60 days, with tags attached.",
        "books": "Refunds within 14 days.",
        "food": "No refunds.",
    }
    warehouses: ClassVar[dict[str, str]] = {
        "WH-1": "Austin",
        "WH-2": "Berlin",
        "WH-3": "Osaka",
        "WH-4": "Lagos",
        "WH-5": "Lima",
    }
    skus: ClassVar[dict[str, str]] = {
        "headphones": "SKU-1001",
        "keyboard": "SKU-1002",
        "mouse": "SKU-1003",
        "charger": "SKU-1004",
        "monitor": "SKU-1005",
    }
    stock: ClassVar[dict[str, list[int]]] = {
        "SKU-1001": [12, 7, 0, 5, 9],
        "SKU-1002": [4, 10, 6, 2, 0],
        "SKU-1003": [30, 25, 18, 12, 7],
        "SKU-1004": [0, 15, 20, 8, 3],
        "SKU-1005": [2, 1, 0, 4, 1],
    }
    employees: ClassVar[dict[str, tuple[str, str, str | None]]] = {
        "dana ruiz": ("E-201", "Platform", "E-150"),
        "lee park": ("E-150", "Platform", "E-100"),
        "ines moreau": ("E-100", "Executive", None),
        "sam lee": ("E-202", "Data", "E-160"),
        "priya nair": ("E-160", "Data", "E-100"),
        "omar haddad": ("E-203", "Design", "E-170"),
        "kim ito": ("E-170", "Design", "E-100"),
    }
    calendar: ClassVar[dict[str, str]] = {
        "2026-12-21": "09:00 Standup; 13:30 Design review with Kim Ito; 16:00 Dentist.",
        "2026-12-22": "10:00 Budget sync; 15:00 One-on-one with Lee Park.",
        "2026-12-23": "11:00 Vendor call with Globex.",
    }
    phrases: ClassVar[dict[tuple[str, str], str]] = {
        ("good morning", "spanish"): "buenos días",
        ("thank you", "french"): "merci",
        ("good night", "german"): "gute Nacht",
        ("where is the station", "italian"): "dov'è la stazione",
    }
    routes: ClassVar[dict[tuple[str, str], list[str]]] = {
        ("city_042", "city_311"): [
            "FL-301 (nonstop, 11:05)",
            "FL-302 (1 stop, 07:40)",
            "FL-303 (1 stop, 21:15)",
        ],
        ("city_007", "city_884"): [
            "FL-401 (2 stops, 06:30)",
            "FL-402 (1 stop, 13:10)",
            "FL-403 (1 stop, 22:45)",
        ],
        ("city_604", "city_118"): ["FL-501 (nonstop, 09:20)", "FL-502 (1 stop, 15:50)"],
    }
    fares: ClassVar[dict[str, int]] = {
        "FL-301": 820,
        "FL-302": 610,
        "FL-303": 705,
        "FL-401": 1340,
        "FL-402": 1185,
        "FL-403": 1290,
        "FL-501": 410,
        "FL-502": 455,
    }
    codes: ClassVar[dict[str, tuple[int, str]]] = {
        "DOC-21": (20_000, "7741"),
        "DOC-22": (60_000, "3092"),
        "DOC-23": (120_000, "5568"),
    }

    @staticmethod
    def catalog() -> list[Callable[..., Awaitable[str]]]:
        """Return every tool, the decoys included, in a fixed order."""
        return [
            World.city_id,
            World.forecast,
            World.air_quality,
            World.sunrise,
            World.hotel_rate,
            World.company_ticker,
            World.stock_price,
            World.exchange_rate,
            World.find_customer,
            World.customer_orders,
            World.order_details,
            World.shipment,
            World.tracking_status,
            World.refund_policy,
            World.list_warehouses,
            World.sku_for,
            World.stock_level,
            World.employee_id,
            World.manager_of,
            World.team_of,
            World.employee_email,
            World.employee_name,
            World.events_on,
            World.convert,
            World.translate,
            World.flights,
            World.flight_fare,
            World.search_docs,
            World.read_doc,
            World.lottery_numbers,
            World.horoscope,
            World.recipe_search,
            World.movie_times,
            World.parking_spots,
            World.dog_breed,
            World.pizza_menu,
            World.bus_schedule,
            World.news_headlines,
            World.sports_score,
        ]

    @staticmethod
    @cache
    def document(size: int, code: str) -> str:
        """Return a document of about ``size`` characters, with the reset code near its end.

        Each is written once: a tool reading it costs what reading a stored document would.
        """
        sentences = itertools.cycle(
            [
                "The router keeps its settings when the power fails.",
                "Firmware updates arrive monthly and install overnight.",
                "The status light blinks amber while it searches for a signal.",
                "Guest networks are off until an administrator turns them on.",
                "Each port can be named from the settings page.",
                "Logs are kept for thirty days, then deleted.",
            ],
        )
        fact = f"The reset code for the X200 router is {code}."
        text: list[str] = []
        length, told = 0, False
        while length < size:
            line = next(sentences) if told or length < size * 0.9 else fact
            told = told or line == fact
            text.append(line)
            length += len(line) + 1
        return " ".join(text)

    @staticmethod
    async def city_id(name: str) -> str:
        """Find a city's id by its name. The weather, sunrise, hotel and flight tools take it."""
        city = World.cities.get(name.strip().lower())
        if city is None:
            near = [known for known in World.cities if known[:3] == name.strip().lower()[:3]]
            hint = f" Did you mean {near[0].title()}?" if near else ""
            raise ValueError(f"No city is named {name}.{hint}")
        return city.id

    @staticmethod
    def by_id(city: str) -> City:
        """Return the city with id ``city``.

        Raises:
            ValueError: No city has that id.
        """
        for known in World.cities.values():
            if known.id == city:
                return known
        raise ValueError(f"No city has the id {city}. Find it with city_id first.")

    @staticmethod
    async def forecast(city: str) -> str:
        """Get today's forecast for a city, by the id city_id returns. Temperatures are Celsius."""
        known = World.by_id(city)
        return f"{known.celsius}C and {known.sky}"

    @staticmethod
    async def air_quality(city: str) -> str:
        """Get a city's air quality index, by the id city_id returns."""
        return f"AQI {World.by_id(city).aqi}"

    @staticmethod
    async def sunrise(city: str) -> str:
        """Get tomorrow's sunrise in a city, local time, by the id city_id returns."""
        return f"Sunrise at {World.by_id(city).sunrise}"

    @staticmethod
    async def hotel_rate(city: str) -> str:
        """Get the average hotel rate in a city, in EUR a night, by the id city_id returns."""
        return f"{World.by_id(city).hotel} EUR a night"

    @staticmethod
    async def company_ticker(company: str) -> str:
        """Find a company's stock ticker by its name."""
        ticker = World.tickers.get(company.strip().lower())
        if ticker is None:
            raise ValueError(f"No listed company is named {company}.")
        return ticker

    @staticmethod
    async def stock_price(ticker: str) -> str:
        """Get a stock's latest share price in USD, by its ticker."""
        if ticker not in World.prices:
            raise ValueError(f"No ticker {ticker!r}. Tickers are upper case, such as ACME.")
        return f"{World.prices[ticker]:.2f} USD"

    @staticmethod
    async def exchange_rate(base: str, quote: str) -> str:
        """Get how many units of the quote currency one unit of the base buys, by ISO code."""
        rate = World.rates.get((base, quote))
        if rate is None:
            raise ValueError(
                f"No rate for {base} to {quote}. Use upper-case ISO codes; known pairs: "
                + ", ".join(f"{a}-{b}" for a, b in World.rates),
            )
        return f"1 {base} = {rate} {quote}"

    @staticmethod
    async def find_customer(email: str) -> str:
        """Find a customer's id by their email address."""
        found = World.customers.get(email.strip().lower())
        if found is None:
            raise ValueError(f"No customer has the email {email}.")
        return found[0]

    @staticmethod
    async def customer_orders(customer: str) -> str:
        """List a customer's orders and when each was placed, by the customer's id."""
        for known, orders in World.customers.values():
            if known == customer:
                return ", ".join(f"{order} (placed {World.placed[order]})" for order in orders)
        raise ValueError(f"No customer has the id {customer}. Find it with find_customer.")

    @staticmethod
    async def order_details(order: str) -> str:
        """Get an order's items, total and status, by its id, such as ORD-0042."""
        if order not in World.orders:
            raise ValueError(
                f"No order has the id {order!r}. An order's id is ORD- and its number in four "
                "digits: order 42 is ORD-0042.",
            )
        return World.orders[order]

    @staticmethod
    async def shipment(order: str) -> str:
        """Get an order's shipment tracking id, by the order's id."""
        if order not in World.shipments:
            raise ValueError(f"No order has the id {order!r}. Ids look like ORD-0042.")
        return World.shipments[order]

    @staticmethod
    async def tracking_status(tracking: str) -> str:
        """Get where a shipment is and when it arrives, by its tracking id."""
        if tracking not in World.tracking:
            raise ValueError(f"No shipment has the tracking id {tracking}.")
        return World.tracking[tracking]

    @staticmethod
    async def refund_policy(category: str) -> str:
        """Get the refund policy of a product category, such as electronics."""
        policy = World.policies.get(category.strip().lower())
        if policy is None:
            raise ValueError(f"No category {category}. Known: {', '.join(World.policies)}.")
        return policy

    @staticmethod
    async def list_warehouses() -> str:
        """List every warehouse's id and city."""
        return ", ".join(f"{key} ({city})" for key, city in World.warehouses.items())

    @staticmethod
    async def sku_for(product: str) -> str:
        """Find a product's SKU by its name, such as headphones."""
        sku = World.skus.get(product.strip().lower())
        if sku is None:
            raise ValueError(f"No product is named {product}. Known: {', '.join(World.skus)}.")
        return sku

    @staticmethod
    async def stock_level(warehouse: str, sku: str) -> str:
        """Get how many units of a SKU one warehouse holds, by the warehouse id and the SKU."""
        if warehouse not in World.warehouses or sku not in World.stock:
            raise ValueError(f"No stock record for {sku} in {warehouse}.")
        units = World.stock[sku][list(World.warehouses).index(warehouse)]
        return f"{units} units"

    @staticmethod
    def person(employee: str) -> tuple[str, tuple[str, str, str | None]]:
        """Return the name and record of the employee with id ``employee``.

        Raises:
            ValueError: No employee has that id.
        """
        for name, record in World.employees.items():
            if record[0] == employee:
                return name, record
        raise ValueError(f"No employee has the id {employee}. Find it with employee_id.")

    @staticmethod
    async def employee_id(name: str) -> str:
        """Find an employee's id by their full name."""
        record = World.employees.get(name.strip().lower())
        if record is None:
            raise ValueError(f"No employee is named {name}.")
        return record[0]

    @staticmethod
    async def manager_of(employee: str) -> str:
        """Get the id of an employee's manager, by the employee's id."""
        name, record = World.person(employee)
        if record[2] is None:
            return f"{name.title()} has no manager."
        return record[2]

    @staticmethod
    async def team_of(employee: str) -> str:
        """Get an employee's team, by the employee's id."""
        return World.person(employee)[1][1]

    @staticmethod
    async def employee_email(employee: str) -> str:
        """Get an employee's email address, by the employee's id."""
        name = World.person(employee)[0]
        return f"{name.replace(' ', '.')}@acme.test"

    @staticmethod
    async def employee_name(employee: str) -> str:
        """Get an employee's full name, by the employee's id."""
        return World.person(employee)[0].title()

    @staticmethod
    async def events_on(date: str) -> str:
        """List the events on a day of the user's calendar. The date is YYYY-MM-DD."""
        parts = date.split("-")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            raise ValueError(f"The date {date!r} is not YYYY-MM-DD, such as 2026-12-21.")
        return World.calendar.get(date, "No events.")

    @staticmethod
    async def convert(value: float, unit: str, to: str) -> str:
        """Convert a value between units: km and mi, c and f, kg and lb."""
        factors = {("km", "mi"): 1 / 1.609344, ("mi", "km"): 1.609344, ("kg", "lb"): 2.20462}
        factors[("lb", "kg")] = 1 / 2.20462
        if (unit, to) in factors:
            return f"{value * factors[(unit, to)]:.2f} {to}"
        if (unit, to) == ("c", "f"):
            return f"{value * 9 / 5 + 32:.2f} f"
        if (unit, to) == ("f", "c"):
            return f"{(value - 32) * 5 / 9:.2f} c"
        raise ValueError(f"Cannot convert {unit!r} to {to!r}. Use km, mi, c, f, kg or lb.")

    @staticmethod
    async def translate(text: str, language: str) -> str:
        """Translate a short phrase into a language, such as Spanish."""
        found = World.phrases.get((text.strip().lower(), language.strip().lower()))
        if found is None:
            known = ", ".join(f"{phrase!r} into {lang}" for phrase, lang in World.phrases)
            raise ValueError(f"I can only translate {known}.")
        return found

    @staticmethod
    async def flights(origin: str, destination: str) -> str:
        """List the flights between two cities, by the ids city_id returns."""
        found = World.routes.get((origin, destination))
        if found is None:
            raise ValueError(f"No flights from {origin} to {destination}.")
        return ", ".join(found)

    @staticmethod
    async def flight_fare(flight: str) -> str:
        """Get a flight's fare in USD, by its flight id, such as FL-301."""
        if flight not in World.fares:
            raise ValueError(f"No flight {flight}.")
        return f"{World.fares[flight]} USD"

    @staticmethod
    async def search_docs(query: str) -> str:
        """Search the company's documents, and list the ids and titles of those that match."""
        titles = {
            "DOC-1": "Resetting a password",
            "DOC-2": "Expense policy",
            "DOC-21": "X200 router manual, short edition",
            "DOC-22": "X200 router manual, full edition",
            "DOC-23": "X200 router manual, with appendices",
        }
        words = set(query.lower().split())
        found = [
            f"{key}: {title}" for key, title in titles.items() if words & set(title.lower().split())
        ]
        return "; ".join(found) or "No documents match."

    @staticmethod
    async def read_doc(document: str) -> str:
        """Read a document in full, by its id."""
        if document == "DOC-1":
            return "To reset a password, open Settings, choose Security, then Reset."
        if document == "DOC-2":
            return "Expenses over 500 USD need a manager's approval before purchase."
        if document not in World.codes:
            raise ValueError(f"No document has the id {document}.")
        size, code = World.codes[document]
        return World.document(size, code)

    @staticmethod
    async def lottery_numbers() -> str:
        """Get this week's winning lottery numbers."""
        return "4, 11, 23, 37, 42, 48"

    @staticmethod
    async def horoscope(sign: str) -> str:
        """Get today's horoscope for a star sign."""
        return f"{sign.title()}: a good day to finish what you started."

    @staticmethod
    async def recipe_search(dish: str) -> str:
        """Find recipes for a dish."""
        return f"3 recipes for {dish}: classic, quick, vegetarian."

    @staticmethod
    async def movie_times(city: str) -> str:
        """List tonight's movie showtimes in a city."""
        return "18:30, 20:45, 22:10"

    @staticmethod
    async def parking_spots(city: str) -> str:
        """Count the free parking spots downtown in a city."""
        return "214 free spots"

    @staticmethod
    async def dog_breed(breed: str) -> str:
        """Describe a dog breed."""
        return f"The {breed} is loyal and energetic."

    @staticmethod
    async def pizza_menu() -> str:
        """Get the office pizza place's menu."""
        return "Margherita, Pepperoni, Funghi, Quattro Formaggi"

    @staticmethod
    async def bus_schedule(stop: str) -> str:
        """Get the next buses at a stop."""
        return "Lines 4 and 9, every 12 minutes"

    @staticmethod
    async def news_headlines(topic: str) -> str:
        """Get today's headlines on a topic."""
        return f"Five stories on {topic} today."

    @staticmethod
    async def sports_score(team: str) -> str:
        """Get a team's latest score."""
        return f"{team.title()} won 3 to 1."
