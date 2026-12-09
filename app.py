import csv
import math
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
from PIL import Image, ImageDraw, UnidentifiedImageError

SAMPLE_IMAGE_DIRECTORY = Path(__file__).parent / "sample_images" / "coins"
ANSWER_CSV_PATH = SAMPLE_IMAGE_DIRECTORY / "answers.csv"
DIFFERENCE_IMAGE_DIRECTORY = Path(__file__).parent / "sample_images" / "diff"
DIFFERENCE_ANSWER_CSV_PATH = DIFFERENCE_IMAGE_DIRECTORY / "answers.csv"
DETECTION_MAX_DIMENSION = 1200
COIN_DENOMINATIONS = (10, 50, 100, 500)
MIN_COPPER_SATURATION = 100
MAX_SILVER_SATURATION = 40
DIFFERENCE_THRESHOLD = 35
MIN_DIFFERENCE_AREA = 100
DIFFERENCE_BOX_PADDING = 2
MIN_ALIGNMENT_CORRELATION = 0.8
DIFFERENCE_TIME_LIMIT_SECONDS = 60
DIFFERENCE_CLICK_TOLERANCE = 10


def load_sample_names() -> list[str]:
    with ANSWER_CSV_PATH.open(encoding="utf-8-sig", newline="") as answer_file:
        reader = csv.DictReader(answer_file)
        if "file" not in (reader.fieldnames or []):
            raise ValueError("정답 CSV에 'file' 열이 없습니다.")

        sample_names = []
        seen_names = set()
        for row_number, row in enumerate(reader, start=2):
            filename = (row.get("file") or "").strip()
            if not filename:
                raise ValueError(f"정답 CSV {row_number}행에 파일명이 없습니다.")
            if Path(filename).name != filename:
                raise ValueError(f"허용되지 않는 예제 파일 경로입니다: {filename}")
            if filename in seen_names:
                raise ValueError(f"정답 CSV에 중복 파일명이 있습니다: {filename}")

            image_path = SAMPLE_IMAGE_DIRECTORY / filename
            if not image_path.is_file():
                raise FileNotFoundError(f"예제 이미지 파일이 없습니다: {image_path}")

            sample_names.append(filename)
            seen_names.add(filename)

        if not sample_names:
            raise ValueError("정답 CSV에 예제 이미지가 없습니다.")

        return sample_names


def load_difference_pair_names() -> list[str]:
    with DIFFERENCE_ANSWER_CSV_PATH.open(encoding="utf-8-sig", newline="") as answer_file:
        reader = csv.DictReader(answer_file)
        if "pair" not in (reader.fieldnames or []):
            raise ValueError("차이 그림 정답 CSV에 'pair' 열이 없습니다.")

        pair_names = []
        seen_names = set()
        for row_number, row in enumerate(reader, start=2):
            pair_name = (row.get("pair") or "").strip()
            if not pair_name:
                raise ValueError(f"차이 그림 정답 CSV {row_number}행에 쌍 이름이 없습니다.")
            if Path(pair_name).name != pair_name:
                raise ValueError(f"허용되지 않는 차이 그림 쌍 이름입니다: {pair_name}")
            if pair_name in seen_names:
                raise ValueError(f"차이 그림 정답 CSV에 중복 쌍 이름이 있습니다: {pair_name}")

            for suffix in ("a", "b"):
                image_path = DIFFERENCE_IMAGE_DIRECTORY / f"{pair_name}_{suffix}.png"
                if not image_path.is_file():
                    raise FileNotFoundError(f"차이 그림 예제 파일이 없습니다: {image_path}")

            pair_names.append(pair_name)
            seen_names.add(pair_name)

        if not pair_names:
            raise ValueError("차이 그림 정답 CSV에 이미지 쌍이 없습니다.")

        return pair_names


def decode_image(image_bytes: bytes) -> Image.Image:
    with Image.open(BytesIO(image_bytes)) as source_image:
        source_image.load()
        return source_image.convert("RGB")


def detect_coin_candidates(image: Image.Image) -> list[tuple[int, int, int]]:
    rgb_image = np.asarray(image.convert("RGB"))
    height, width = rgb_image.shape[:2]
    scale = DETECTION_MAX_DIMENSION / max(width, height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    if (resized_width, resized_height) != (width, height):
        rgb_image = cv2.resize(
            rgb_image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )

    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    blurred_image = cv2.medianBlur(gray_image, 5)
    circles = cv2.HoughCircles(
        blurred_image,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=105,
        param1=100,
        param2=35,
        minRadius=60,
        maxRadius=130,
    )
    if circles is None:
        return []

    return sorted(
        (
            round(center_x / scale),
            round(center_y / scale),
            round(radius / scale),
        )
        for center_x, center_y, radius in circles[0]
    )


def _classify_coin_candidate(
    hsv_image: np.ndarray,
    gray_image: np.ndarray,
    candidate: tuple[int, int, int],
) -> int | None:
    center_x, center_y, radius = candidate
    half_face_width = round(radius * 0.72)
    half_face_height = round(radius * 0.32)
    left = max(0, center_x - half_face_width)
    right = min(gray_image.shape[1], center_x + half_face_width + 1)
    top = max(0, center_y - half_face_height)
    bottom = min(gray_image.shape[0], center_y + half_face_height + 1)
    gray_face = gray_image[top:bottom, left:right]
    hsv_face = hsv_image[top:bottom, left:right]
    if gray_face.size == 0:
        return None

    y_offsets, x_offsets = np.ogrid[top - center_y : bottom - center_y, left - center_x : right - center_x]
    distance_squared = x_offsets**2 + y_offsets**2
    color_mask = (distance_squared >= (radius * 0.30) ** 2) & (
        distance_squared <= (radius * 0.60) ** 2
    )
    saturation_values = hsv_face[:, :, 1][color_mask]
    if saturation_values.size == 0:
        return None
    median_saturation = float(np.median(saturation_values))

    _, binary_face = cv2.threshold(
        gray_face,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        binary_face,
        connectivity=8,
    )
    minimum_area = max(40, round(binary_face.size * 0.015))
    digit_widths = [
        (
            int(component_stats[index, cv2.CC_STAT_LEFT]),
            int(component_stats[index, cv2.CC_STAT_WIDTH]),
        )
        for index in range(1, component_count)
        if component_stats[index, cv2.CC_STAT_AREA] >= minimum_area
        and component_stats[index, cv2.CC_STAT_WIDTH] >= round(radius * 0.18)
        and component_stats[index, cv2.CC_STAT_HEIGHT] >= round(radius * 0.20)
    ]
    digit_widths.sort()
    if len(digit_widths) == 2:
        if median_saturation >= MIN_COPPER_SATURATION:
            return 10
        if median_saturation <= MAX_SILVER_SATURATION:
            return 50
        return None

    if len(digit_widths) != 3 or median_saturation > MAX_SILVER_SATURATION:
        return None

    first_digit_width = digit_widths[0][1]
    other_digit_width = float(np.median([digit[1] for digit in digit_widths[1:]]))
    first_digit_ratio = first_digit_width / other_digit_width
    if first_digit_ratio <= 0.97:
        return 100
    if first_digit_ratio >= 0.98:
        return 500
    return None


def summarize_coin_candidates(
    image: Image.Image,
    candidates: list[tuple[int, int, int]],
) -> tuple[dict[int, int], int | None, list[tuple[int, int, int]]]:
    rgb_image = np.asarray(image.convert("RGB"))
    hsv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    counts = {denomination: 0 for denomination in COIN_DENOMINATIONS}
    uncertain_candidates = []

    for candidate in candidates:
        denomination = _classify_coin_candidate(hsv_image, gray_image, candidate)
        if denomination is None:
            uncertain_candidates.append(candidate)
        else:
            counts[denomination] += 1

    total_won = (
        sum(denomination * count for denomination, count in counts.items())
        if not uncertain_candidates
        else None
    )
    return counts, total_won, uncertain_candidates


def detect_difference_regions(
    reference_image: Image.Image,
    comparison_image: Image.Image,
) -> list[tuple[int, int, int, int]]:
    if reference_image.size != comparison_image.size:
        raise ValueError("비교할 두 이미지의 크기가 같아야 합니다.")

    reference_rgb = np.asarray(reference_image.convert("RGB"))
    comparison_rgb = np.asarray(comparison_image.convert("RGB"))
    reference_gray = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY)
    comparison_gray = cv2.cvtColor(comparison_rgb, cv2.COLOR_RGB2GRAY)
    height, width = reference_gray.shape
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7)
    correlation, warp_matrix = cv2.findTransformECC(
        reference_gray,
        comparison_gray,
        warp_matrix,
        cv2.MOTION_EUCLIDEAN,
        criteria,
    )
    if correlation < MIN_ALIGNMENT_CORRELATION:
        raise ValueError("이미지 정렬 신뢰도가 낮아 차이 영역을 확정할 수 없습니다.")

    image_size = (width, height)
    aligned_comparison = cv2.warpAffine(
        comparison_rgb,
        warp_matrix,
        image_size,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_pixels = cv2.warpAffine(
        np.full((height, width), 255, dtype=np.uint8),
        warp_matrix,
        image_size,
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    pixel_difference = cv2.absdiff(reference_rgb, aligned_comparison).max(axis=2)
    difference_mask = ((pixel_difference > DIFFERENCE_THRESHOLD) & (valid_pixels > 0)).astype(
        np.uint8
    )
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        difference_mask,
        connectivity=8,
    )

    regions = []
    for index in range(1, component_count):
        x, y, region_width, region_height, area = component_stats[index]
        if area < MIN_DIFFERENCE_AREA:
            continue

        left = max(0, int(x) - DIFFERENCE_BOX_PADDING)
        top = max(0, int(y) - DIFFERENCE_BOX_PADDING)
        right = min(width, int(x + region_width) + DIFFERENCE_BOX_PADDING)
        bottom = min(height, int(y + region_height) + DIFFERENCE_BOX_PADDING)
        regions.append((left, top, right - left, bottom - top))

    return sorted(regions, key=lambda region: (region[1], region[0]))


def map_component_click_to_image(
    component_value: dict[str, object],
    image_size: tuple[int, int],
) -> tuple[int, int] | None:
    click_x = component_value.get("x")
    click_y = component_value.get("y")
    display_width = component_value.get("width")
    display_height = component_value.get("height")
    if not all(
        isinstance(value, (int, float))
        for value in (click_x, click_y, display_width, display_height)
    ):
        return None
    if display_width <= 0 or display_height <= 0:
        return None

    image_width, image_height = image_size
    return (
        round(click_x * image_width / display_width),
        round(click_y * image_height / display_height),
    )


def find_clicked_difference(
    click_x: int,
    click_y: int,
    regions: list[tuple[int, int, int, int]],
) -> int | None:
    for index, (x, y, width, height) in enumerate(regions):
        if (
            x - DIFFERENCE_CLICK_TOLERANCE <= click_x <= x + width + DIFFERENCE_CLICK_TOLERANCE
            and y - DIFFERENCE_CLICK_TOLERANCE <= click_y <= y + height + DIFFERENCE_CLICK_TOLERANCE
        ):
            return index
    return None


def start_difference_attempt(pair_index: int) -> None:
    st.session_state["difference_game_pair_index"] = pair_index
    st.session_state["difference_game_status"] = "playing"
    st.session_state["difference_game_started_at"] = time.monotonic()
    st.session_state["difference_game_found"] = set()
    st.session_state["difference_game_attempt"] += 1
    st.session_state["difference_game_last_click"] = None
    st.session_state["difference_game_feedback"] = None


@st.fragment(run_every=1)
def render_difference_game(pair_names: list[str]) -> None:
    state = st.session_state
    state.setdefault("difference_game_pair_index", 0)
    state.setdefault("difference_game_status", "ready")
    state.setdefault("difference_game_started_at", None)
    state.setdefault("difference_game_found", set())
    state.setdefault("difference_game_attempt", 0)
    state.setdefault("difference_game_last_click", None)
    state.setdefault("difference_game_feedback", None)

    pair_index = state["difference_game_pair_index"]
    if not 0 <= pair_index < len(pair_names):
        st.error("게임 쌍 선택 상태가 올바르지 않습니다. 앱을 새로고침하세요.")
        return

    pair_name = pair_names[pair_index]
    pair_state_key = f"difference_game_sample_{pair_name}"
    if pair_state_key not in state:
        reference_path = DIFFERENCE_IMAGE_DIRECTORY / f"{pair_name}_a.png"
        comparison_path = DIFFERENCE_IMAGE_DIRECTORY / f"{pair_name}_b.png"
        try:
            with Image.open(reference_path) as source_image:
                reference_image = source_image.convert("RGB")
            with Image.open(comparison_path) as source_image:
                comparison_image = source_image.convert("RGB")
            regions = detect_difference_regions(reference_image, comparison_image)
        except (OSError, UnidentifiedImageError, ValueError, cv2.error) as error:
            st.error(f"{pair_name} 차이 그림을 분석하지 못했습니다: {error}")
            return
        state[pair_state_key] = (reference_image, comparison_image, regions)

    reference_image, comparison_image, regions = state[pair_state_key]
    if not regions:
        st.error(f"{pair_name}에서 차이 영역을 찾지 못했습니다.")
        return

    status = state["difference_game_status"]
    found_regions = state["difference_game_found"]
    attempt = state["difference_game_attempt"]
    if status == "ready":
        st.write(f"제한 시간 {DIFFERENCE_TIME_LIMIT_SECONDS}초 안에 A 사진에서 차이 {len(regions)}개를 찾아 클릭하세요.")
        if st.button("게임 시작", key=f"difference_start_{pair_index}"):
            start_difference_attempt(pair_index)
            st.rerun(scope="fragment")
        return

    if status == "playing":
        started_at = state["difference_game_started_at"]
        if not isinstance(started_at, (int, float)):
            st.error("게임 시작 시간을 확인할 수 없습니다. 앱을 새로고침하세요.")
            return

        remaining_seconds = max(
            0,
            math.ceil(DIFFERENCE_TIME_LIMIT_SECONDS - (time.monotonic() - started_at)),
        )
        st.metric("남은 시간", f"{remaining_seconds}초")
        if remaining_seconds == 0:
            state["difference_game_status"] = "timeout"
            status = "timeout"
        else:
            image_columns = st.columns(2)
            with image_columns[0]:
                st.markdown("#### A 사진 · 클릭")
                click_value = streamlit_image_coordinates(
                    reference_image,
                    width="stretch",
                    key=f"difference_click_{pair_index}_{attempt}",
                )
            with image_columns[1]:
                st.markdown("#### B 사진 · 비교")
                st.image(comparison_image, width="stretch")

            if isinstance(click_value, dict):
                click_event = click_value.get("unix_time")
                if (
                    isinstance(click_event, (int, float))
                    and click_event != state["difference_game_last_click"]
                ):
                    state["difference_game_last_click"] = click_event
                    image_click = map_component_click_to_image(click_value, reference_image.size)
                    if image_click is None:
                        state["difference_game_feedback"] = (
                            "error",
                            "클릭 좌표를 읽지 못했습니다. 다시 클릭하세요.",
                        )
                    else:
                        clicked_region = find_clicked_difference(*image_click, regions)
                        if clicked_region is None:
                            state["difference_game_feedback"] = ("error", "다른 곳입니다. 다시 찾아보세요.")
                        elif clicked_region in found_regions:
                            state["difference_game_feedback"] = ("info", "이미 찾은 차이입니다.")
                        else:
                            found_regions.add(clicked_region)
                            state["difference_game_feedback"] = ("success", "정답입니다!")
                            if len(found_regions) == len(regions):
                                state["difference_game_status"] = "complete"
                                status = "complete"

            st.progress(len(found_regions) / len(regions), text=f"찾은 차이: {len(found_regions)}/{len(regions)}")
            feedback = state["difference_game_feedback"]
            if feedback is not None:
                feedback_kind, feedback_message = feedback
                if feedback_kind == "success":
                    st.success(feedback_message)
                elif feedback_kind == "info":
                    st.info(feedback_message)
                else:
                    st.error(feedback_message)

            if status == "playing":
                return

    if status == "complete":
        st.success(f"{len(regions)}개 차이를 모두 찾았습니다!")
        if pair_index + 1 < len(pair_names):
            if st.button("다음 쌍 시작", key=f"difference_next_{pair_index}_{attempt}"):
                start_difference_attempt(pair_index + 1)
                st.rerun(scope="fragment")
        else:
            st.success("두 이미지 쌍을 모두 완료했습니다.")
            if st.button("처음부터", key=f"difference_restart_{attempt}"):
                start_difference_attempt(0)
                st.rerun(scope="fragment")
    elif status == "timeout":
        st.warning(f"시간이 끝났습니다. {len(found_regions)}/{len(regions)}개를 찾았습니다.")
        action_columns = st.columns(2)
        with action_columns[0]:
            if st.button("다시 시도", key=f"difference_retry_{pair_index}_{attempt}"):
                start_difference_attempt(pair_index)
                st.rerun(scope="fragment")
        with action_columns[1]:
            if pair_index + 1 < len(pair_names):
                if st.button("다음 쌍 시작", key=f"difference_next_{pair_index}_{attempt}"):
                    start_difference_attempt(pair_index + 1)
                    st.rerun(scope="fragment")
            elif st.button("처음부터", key=f"difference_restart_{attempt}"):
                start_difference_attempt(0)
                st.rerun(scope="fragment")


def show_preview(image_bytes: bytes, caption: str) -> None:
    try:
        image = decode_image(image_bytes)
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"이미지를 읽지 못했습니다: {error}")
        return

    try:
        candidates = detect_coin_candidates(image)
        counts, total_won, uncertain_candidates = summarize_coin_candidates(image, candidates)
    except cv2.error as error:
        st.error(f"동전 영상 분석에 실패했습니다: {error}")
        return

    annotated_image = image.copy()
    drawing = ImageDraw.Draw(annotated_image)
    line_width = max(2, round(min(image.size) / 300))
    marker_radius = max(3, line_width + 1)
    uncertain_set = set(uncertain_candidates)
    for candidate in candidates:
        center_x, center_y, radius = candidate
        color = (255, 165, 0) if candidate in uncertain_set else (0, 255, 0)
        drawing.ellipse(
            (
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ),
            outline=color,
            width=line_width,
        )
        drawing.ellipse(
            (
                center_x - marker_radius,
                center_y - marker_radius,
                center_x + marker_radius,
                center_y + marker_radius,
            ),
            fill=color,
        )

    st.image(annotated_image, caption=caption)
    st.caption(f"해상도: {image.width} × {image.height} px")
    st.caption(f"동전 후보: {len(candidates)}개")

    if not candidates:
        st.warning("동전 후보를 찾지 못했습니다. 이미지나 조명을 바꿔 다시 시도하세요.")
        return
    if uncertain_candidates:
        st.warning(
            f"액면 판별이 불확실한 후보가 {len(uncertain_candidates)}개 있습니다. "
            "초록색 원은 분류된 후보, 주황색 원은 확인이 필요한 후보입니다. "
            "총액은 확정하지 않습니다."
        )

    result_columns = st.columns(5)
    for column, denomination in zip(result_columns, COIN_DENOMINATIONS):
        column.metric(f"{denomination}원", f"{counts[denomination]}개")
    total_label = "확인 필요" if total_won is None else f"{total_won:,}원"
    result_columns[4].metric("합계", total_label)


def main() -> None:
    st.set_page_config(page_title="한국 동전 인식", layout="centered")

    st.title("한국 동전 인식")
    st.write("전통적 영상 처리로 한국 동전의 개수와 합계를 확인하는 앱입니다.")
    coin_tab, difference_tab = st.tabs(("동전 인식", "틀린 그림 찾기"))

    with coin_tab:
        st.caption("이미지는 이 로컬 앱에서 메모리로 미리보기만 합니다. 파일이나 데이터베이스에 저장하거나 외부 서비스로 보내지 않습니다.")
        input_mode = st.radio(
            "이미지 입력",
            ("예제 이미지", "파일 업로드", "카메라 촬영"),
            horizontal=True,
        )

        if input_mode == "예제 이미지":
            try:
                sample_names = load_sample_names()
            except (OSError, UnicodeError, csv.Error, ValueError) as error:
                st.error(f"예제 목록을 불러오지 못했습니다: {error}")
                st.stop()

            selected_name = st.selectbox("예제 동전 사진", sample_names)
            selected_path = SAMPLE_IMAGE_DIRECTORY / selected_name
            try:
                image_bytes = selected_path.read_bytes()
            except OSError as error:
                st.error(f"예제 이미지를 읽지 못했습니다: {error}")
            else:
                show_preview(image_bytes, selected_name)
        elif input_mode == "파일 업로드":
            uploaded_file = st.file_uploader(
                "동전 사진 선택",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=False,
            )
            if uploaded_file is None:
                st.info("PNG 또는 JPEG 사진을 선택하세요.")
            else:
                show_preview(uploaded_file.getvalue(), uploaded_file.name)
        else:
            camera_image = st.camera_input("동전 사진 촬영")
            if camera_image is None:
                st.info("카메라 권한을 허용한 뒤 사진을 촬영하세요.")
            else:
                show_preview(camera_image.getvalue(), "카메라 촬영 사진")

    with difference_tab:
        st.caption("예제 사진만 메모리에서 비교합니다. 게임 사진은 저장하거나 외부 서비스로 보내지 않습니다.")
        try:
            difference_pair_names = load_difference_pair_names()
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            st.error(f"차이 그림 예제 목록을 불러오지 못했습니다: {error}")
        else:
            render_difference_game(difference_pair_names)


if __name__ == "__main__":
    main()
