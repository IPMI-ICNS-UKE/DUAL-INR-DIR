from pathlib import Path

import SimpleITK as sitk

from convert_dirlab_common import (
    build_arg_parser,
    ensure_case_folders,
    extract_archive,
    flip_landmarks_z,
    segment_with_totalsegmentator,
    parse_meta,
    read_landmarks,
    read_raw_image,
    resolve_output_folder,
    save_metadata,
    temporary_directory,
    write_landmarks,
)


RAW_META = {
    1: """Image Dims: 512 x 512 x 121
Voxels (mm): 0.625 x 0.625 x 2.5
Features (#): 773
Displacement (mm): 25.90 (11.57)
Repeats (#/#): 150/3
Observers (mm): 0.65 (0.73)
Lowest Error (mm): 0.71 (0.81)""",
    2: """Image Dims: 512 x 512 x 102
Voxels (mm): 0.645 x 0.645 x 2.5
Features (#): 612
Displacement (mm): 21.77 (6.46)
Repeats (#/#): 150/3
Observers (mm): 1.06 (1.51)
Lowest Error (mm): 1.46 (2.28)""",
    3: """Image Dims: 512 x 512 x 126
Voxels (mm): 0.652 x 0.652 x 2.5
Features (#): 1172
Displacement (mm): 12.29 (6.39)
Repeats (#/#): 150/3
Observers (mm): 0.58 (0.87)
Lowest Error (mm): 0.77 (0.77)""",
    4: """Image Dims: 512 x 512 x 126
Voxels (mm): 0.590 x 0.590 x 2.5
Features (#): 786
Displacement (mm): 30.90 (13.49)
Repeats (#/#): 150/3
Observers (mm): 0.71 (0.96)
Lowest Error (mm): Observer Uncertainty Threshold""",
    5: """Image Dims: 512 x 512 x 131
Voxels (mm): 0.647 x 0.647 x 2.5
Features (#): 1029
Displacement (mm): 30.90 (14.05)
Repeats (#/#): 150/3
Observers (mm): 0.65 (0.87)
Lowest Error (mm): 0.71 (0.83)""",
    6: """Image Dims: 512 x 512 x 119
Voxels (mm): 0.633 x 0.633 x 2.5
Features (#): 633
Displacement (mm): 28.32 (9.20)
Repeats (#/#): 150/3
Observers (mm): 1.06 (2.38)
Lowest Error (mm): Observer Uncertainty Threshold""",
    7: """Image Dims: 512 x 512 x 112
Voxels (mm): 0.625 x 0.625 x 2.5
Features (#): 575
Displacement (mm): 21.66 (7.66)
Repeats (#/#): 150/3
Observers (mm): 0.65 (0.78)
Lowest Error (mm): 0.74 (1.06)""",
    8: """Image Dims: 512 x 512 x 115
Voxels (mm): 0.586 x 0.586 x 2.5
Features (#): 791
Displacement (mm): 25.57 (13.61)
Repeats (#/#): 150/3
Observers (mm): 0.96 (3.07)
Lowest Error (mm): Observer Uncertainty Threshold""",
    9: """Image Dims: 512 x 512 x 116
Voxels (mm): 0.664 x 0.664 x 2.5
Features (#): 447
Displacement (mm): 14.84 (10.01)
Repeats (#/#): 150/3
Observers (mm): 1.01 (2.54)
Lowest Error (mm): Observer Uncertainty Threshold""",
    10: """Image Dims: 512 x 512 x 135
Voxels (mm): 0.742 x 0.742 x 2.5
Features (#): 480
Displacement (mm): 22.48 (10.64)
Repeats (#/#): 150/3
Observers (mm): 0.87 (1.65)
Lowest Error (mm): Observer Uncertainty Threshold""",
}


def _read_meta(case_id: int) -> dict:
    return parse_meta(RAW_META[case_id])


def convert() -> None:
    parser = build_arg_parser("Convert raw DIR-Lab COPDGene data into INR-DIR format.")
    args = parser.parse_args()

    output_folder = resolve_output_folder(args.input_folder, args.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    with temporary_directory() as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        for case_id in range(1, 11):
            archive_path = args.input_folder / f"copd{case_id}.zip"
            print(f"Converting COPDGene case {case_id:02d} from {archive_path.name}")
            extract_archive(archive_path, tmp_dir)

            input_case_folder = tmp_dir / f"copd{case_id}"
            output_case_folder = output_folder / f"case_{case_id:02d}"
            folders = ensure_case_folders(output_case_folder)
            meta = _read_meta(case_id)

            moving_landmarks = flip_landmarks_z(
                read_landmarks(input_case_folder / f"copd{case_id}_300_iBH_xyz_r1.txt"),
                meta,
            )
            fixed_landmarks = flip_landmarks_z(
                read_landmarks(input_case_folder / f"copd{case_id}_300_eBH_xyz_r1.txt"),
                meta,
            )
            write_landmarks(
                moving_landmarks,
                folders["landmarks_raw"] / "extreme_landmarks_0.csv",
            )
            write_landmarks(
                fixed_landmarks,
                folders["landmarks_raw"] / "extreme_landmarks_5.csv",
            )

            for phase, suffix in ((0, "i"), (5, "e")):
                print(f"  Writing phase {phase:02d}")
                image = read_raw_image(
                    input_case_folder / f"copd{case_id}_{suffix}BHCT.img",
                    meta,
                )
                image_path = folders["images"] / f"phase_{phase:02d}.nii"
                sitk.WriteImage(image, str(image_path))

                if args.use_totalsegmentator:
                    segment_with_totalsegmentator(
                        image_path=image_path,
                        segmentation_path=output_case_folder / f"segmentations_{phase:02d}.nii",
                        device=args.totalsegmentator_device,
                    )

            save_metadata(output_case_folder, meta)


if __name__ == "__main__":
    convert()
