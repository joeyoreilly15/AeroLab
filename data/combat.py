"""
AeroLab - extra data for the turn-fight, fuel and dogfight pages

* fuel_kg   Approximate internal fuel, rounded from commonly published figures.
* TSFC      ILLUSTRATIVE specific fuel consumption (lb of fuel per lbf of thrust
            per hour). Not engine data.
* Cockpit   Simplified, public-knowledge descriptions. The viewing angles are
            ILLUSTRATIVE assumptions, except the F-16's widely quoted 15 deg over
            the nose and 40 deg over the side.
"""
TSFC_MIL = 0.80          # dry thrust, illustrative
TSFC_AB = 1.90           # full afterburner, illustrative

FUEL_KG = {
    "F-16 Fighting Falcon": 3175, "F-15 Eagle": 6100, "F/A-18C Hornet": 4900,
    "F-22 Raptor": 8200, "F-35A Lightning II": 8280, "Su-27 Flanker": 9400,
}

# bow_frame: a frame across the pilot's forward view
# over_nose / over_side: degrees below the horizon visible ahead and to each side
# rear_blind: half-angle (deg) of the zone behind that is blocked by seat and airframe
FEATURES = {
    "F-16 Fighting Falcon": dict(
        bow_frame=False, over_nose=15, over_side=40, rear_blind=20, helmet_sight=True, vectoring=False,
        irst=False, gun="20 mm M61A1", controls="Fly-by-wire, side stick",
        canopy="Frameless one-piece bubble ahead of the pilot; raised seat reclined 30°.",
        note="Helmet cueing (JHMCS) on later upgraded aircraft."),
    "F-15 Eagle": dict(
        bow_frame=True, over_nose=14, over_side=36, rear_blind=22, helmet_sight=True, vectoring=False,
        irst=False, gun="20 mm M61A1", controls="Hydromechanical with control augmentation",
        canopy="High bubble canopy with a separate windscreen and bow frame.",
        note="Helmet cueing (JHMCS) on upgraded aircraft."),
    "F/A-18C Hornet": dict(
        bow_frame=True, over_nose=13, over_side=34, rear_blind=28, helmet_sight=True, vectoring=False,
        irst=False, gun="20 mm M61A1", controls="Digital fly-by-wire",
        canopy="Bubble-style canopy behind a windscreen with a bow frame.",
        note="Helmet cueing (JHMCS) on upgraded aircraft."),
    "F-22 Raptor": dict(
        bow_frame=False, over_nose=15, over_side=36, rear_blind=28, helmet_sight=False, vectoring=True,
        irst=False, gun="20 mm M61A2", controls="Digital fly-by-wire, side stick",
        canopy="Frameless one-piece canopy.",
        note="No helmet sight in general fleet service; one was being introduced to a unit from 2025."),
    "F-35A Lightning II": dict(
        bow_frame=True, over_nose=15, over_side=32, rear_blind=45, helmet_sight=True, vectoring=False,
        irst=True, gun="25 mm GAU-22/A", controls="Digital fly-by-wire, side stick",
        canopy="One-piece canopy with a forward frame; limited view directly behind.",
        note="The helmet display can show imagery from cameras around the aircraft."),
    "Su-27 Flanker": dict(
        bow_frame=True, over_nose=14, over_side=35, rear_blind=24, helmet_sight=True, vectoring=False,
        irst=True, gun="30 mm GSh-30-1", controls="Fly-by-wire in pitch",
        canopy="Large bubble canopy behind a framed windscreen.",
        note="Helmet-mounted sight and infrared search-and-track."),
}
