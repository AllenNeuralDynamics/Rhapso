import random
import re
import xml.etree.ElementTree as ET


def filter_spimdata_xml(input_path: str, output_path: str) -> None:
    tree = ET.parse(input_path)
    root = tree.getroot()

    seq_desc = root.find("SequenceDescription")
    if seq_desc is None:
        raise RuntimeError("No <SequenceDescription> found in XML.")

    view_setups = seq_desc.find("ViewSetups")
    zgroups = seq_desc.find("ImageLoader/zgroups")
    view_regs = root.find("ViewRegistrations")

    if view_setups is None or zgroups is None or view_regs is None:
        raise RuntimeError(
            "Expected ViewSetups, ImageLoader/zgroups, and ViewRegistrations."
        )

    # Group setups by spatial position, independently of channel/setup IDs.
    pattern = re.compile(
        r"(Tile_X_\d+_Y_\d+_Z_\d+)_ch_(\d+)\.ome\.zarr$"
    )

    available_setups = {
        zg.get("setup") for zg in zgroups.findall("zgroup")
    }
    registered_setups = {
        vr.get("setup") for vr in view_regs.findall("ViewRegistration")
    }
    missing_setups = {
        mv.get("setup")
        for mv in seq_desc.findall("MissingViews/MissingView")
    }

    positions = {}

    for setup in view_setups.findall("ViewSetup"):
        setup_id = setup.findtext("id", "").strip()
        name = setup.findtext("name", "").strip()
        match = pattern.search(name)

        if match is None:
            continue

        position, channel = match.groups()

        if channel not in CHANNELS:
            continue

        if (
            setup_id not in available_setups
            or setup_id not in registered_setups
            or setup_id in missing_setups
        ):
            continue

        channel_setups = positions.setdefault(position, {})

        if channel in channel_setups:
            raise RuntimeError(
                f"Duplicate setup for {position}, channel {channel}."
            )

        channel_setups[channel] = setup_id

    # Only select positions present in every requested channel.
    common_positions = sorted(
        position
        for position, channels in positions.items()
        if all(channel in channels for channel in CHANNELS)
    )

    if len(common_positions) < NUM_TILES:
        raise RuntimeError(
            f"Requested {NUM_TILES} shared positions, but found "
            f"{len(common_positions)} across channels {CHANNELS}."
        )

    selected_positions = sorted(
        random.Random(RANDOM_SEED).sample(common_positions, NUM_TILES)
    )

    keep_setup_ids = {
        positions[position][channel]
        for position in selected_positions
        for channel in CHANNELS
    }

    # Filter image paths.
    for zg in list(zgroups.findall("zgroup")):
        if zg.get("setup") not in keep_setup_ids:
            zgroups.remove(zg)

    # Filter setups and collect their referenced attribute IDs.
    used_attributes = {}

    for setup in list(view_setups.findall("ViewSetup")):
        setup_id = setup.findtext("id", "").strip()

        if setup_id not in keep_setup_ids:
            view_setups.remove(setup)
            continue

        attributes = setup.find("attributes")

        if attributes is not None:
            for attribute in attributes:
                used_attributes.setdefault(attribute.tag, set()).add(
                    (attribute.text or "").strip()
                )

    # Attribute IDs are not necessarily the same as setup IDs.
    for attributes in view_setups.findall("Attributes"):
        keep_ids = used_attributes.get(attributes.get("name"), set())

        for entry in list(attributes):
            if entry.findtext("id", "").strip() not in keep_ids:
                attributes.remove(entry)

    # Keep the original registrations and transforms for selected setups.
    for vr in list(view_regs.findall("ViewRegistration")):
        if vr.get("setup") not in keep_setup_ids:
            view_regs.remove(vr)

    missing_views = seq_desc.find("MissingViews")

    if missing_views is not None:
        for mv in list(missing_views.findall("MissingView")):
            if mv.get("setup") not in keep_setup_ids:
                missing_views.remove(mv)

    tree.write(output_path, encoding="utf-8", xml_declaration=True)

    print(f"Kept {NUM_TILES} tile positions per channel: {CHANNELS}")
    print(f"Total retained channel tiles: {len(keep_setup_ids)}")

    for position in selected_positions:
        print(f"  {position}")

    print(f"Filtered XML written to: {output_path}")


if __name__ == "__main__":
    NUM_TILES = 5
    CHANNELS = ("488", "561", "638")
    RANDOM_SEED = 0

    INPUT_XML = "/Users/sean.fite/Desktop/stitching_rc_spot_channels.xml"
    OUTPUT_XML = "/Users/sean.fite/Desktop/stitching_rc_spot_channels-kept.xml"

    filter_spimdata_xml(INPUT_XML, OUTPUT_XML)
