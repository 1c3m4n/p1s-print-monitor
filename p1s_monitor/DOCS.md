# P1S Print Monitor

## First start

Start the app and choose **Open web UI**. During a print the status should change to **monitoring** and the annotated camera image should update. When the printer is idle, the app waits. With multiple printers, set **camera_entity** to the chamber camera’s entity ID. Auto-discovery uses the Bambu integration's device and its sensor entity IDs. Keep the standard suffixes for print status, stage, current layer, start time, task name, G-code filename, downloaded G-code, printable objects and skipped objects. The app needs the printer's printing stage and running status to assess frames.

| Option | Default | Use |
|---|---|---|
| camera_entity | auto | The single Bambu camera, or an explicit camera entity ID. |
| interval_seconds | 30 | Seconds between checks, adjustable from 5 to 600. A suspected issue brings the next check forward to 5 seconds. |
| spaghetti_threshold | 0.25 | Minimum Obico detection score. Lower values flag more frames. Scores are model outputs and need tuning for the camera, filament and lighting. |
| confirmation_frames | 2 | Number of consecutive fresh assessments of the same issue before an alert. |
| bed_corners | empty | Four camera coordinates copied from the calibration view. Empty enables camera-only monitoring. |
| reference_xy_mm | 0,0;256,0;256,256;0,256 | Physical slicer X,Y coordinates corresponding to those four image points, in the same perimeter order. |
| bed_shift_per_mm | 0,0 | Signed horizontal,vertical movement of the bed in image fractions per millimeter of descent. |

Save and restart after changing options. Downloading and parsing a new sliced file runs in the background. The active job's G-code download sensor and cached print history must agree. Check **Model comparison** in the panel for calibration, file availability, and parsing status.

## Calibrate for loose and missing pieces

1. Use a first-layer view with a fixed camera and visible landmarks. On the stock P1S camera some bed corners can fall outside the image. Use four visible marks of known slicer XY in that case, such as the corners of a wide first-layer rectangle with known placement. A rectangle with corners (68,68), (188,68), (188,188), (68,188) would use `68,68;188,68;188,188;68,188`. Take the positions from your actual sliced placement. A wide rectangle spanning the area of interest reduces extrapolation error.
2. Open **Calibrate the bed outline → Capture calibration frame**. Click those four landmarks in order around their perimeter. Copy the numbers into **bed_corners**, and enter the matching slicer positions in **reference_xy_mm**. Coordinates use the original camera orientation, with image Y increasing downward.
3. For height correction, measure where the same fixed **bed** landmark appears at two known bed depths. Divide the change in normalized image position by millimeters of descent. For example, 36 pixels downward in a 720-pixel image over 20 mm gives `0,0.0025`. This is a linear approximation. Verify the overlay at multiple heights, especially near the frame edges.
4. Save, restart and inspect outlines on a known-good job. The app learns each visible object's appearance and flags a possible shift or disappearance when the original location looks like the bed. The active, partially printed layer is excluded. Skipped objects are excluded.

The parser uses object-marked Bambu-style sliced G-code and projects deposited material at millimeter-scale resolution. Auxiliary paths such as brims, supports and purge lines are excluded from object scoring. A tiny part, overlapping pieces, a dark-on-dark print or a hidden part can remain unassessable. Detachment that leaves a part in the same visible position cannot be verified from this camera. Amber and red outlines indicate candidate shifts and disappearances. An outline is an approximation, especially for tall objects and near the edge of a wide-angle lens.

## Send an alert

[Import the alert automation blueprint](https://my.home-assistant.io/redirect/blueprint_import/?blueprint_url=https%3A%2F%2Fgithub.com%2F1c3m4n%2Fp1s-print-monitor%2Fblob%2Fmain%2Fblueprints%2Fautomation%2Fp1s_problem.yaml). Create an automation from it to get persistent notifications, or customize its actions for your phone.

In **Settings → Automations & scenes → Create automation → Create new automation**, open **Edit in YAML** and paste the following. The built-in notification action works without a phone or a notification integration.

```yaml
alias: P1S print problem
triggers:
  - trigger: event
    event_type: p1s_print_monitor_alert
actions:
  - action: persistent_notification.create
    data:
      title: "P1S print problem on layer {{ trigger.event.data.layer }}"
      message: "{{ trigger.event.data.reason }} during {{ trigger.event.data.task }}. Open P1S Print Monitor for the annotated frame."
      notification_id: "p1s_{{ trigger.event.data.incident_id }}"
mode: queued
```

For a phone alert, replace the action with your actual Companion app notify service. The image is the frame that confirmed the incident.

```yaml
actions:
  - action: notify.mobile_app_your_phone
    data:
      title: "P1S · Layer {{ trigger.event.data.layer }}"
      message: "{{ trigger.event.data.reason }} during {{ trigger.event.data.task }}"
      data:
        image: "{{ trigger.event.data.image }}"
```

The event includes `incident_id`, `observed_at` (UTC), `camera_entity`, `task`, `layer`, `reason`, `issues`, `objects`, `spaghetti_score`, and `image`. A spaghetti issue has ID `spaghetti`. A part issue has ID `object_<slicer ID>` with a `missing` or `shifted` entry in `objects`. Use the incident ID to group notifications if an interrupted API request is retried.

For dashboards and simple state triggers, use `binary_sensor.p1s_print_monitor_problem` and `sensor.p1s_print_monitor_status`. These states are published through the Core REST API and appear in Developer Tools and the entity picker after the first successful check. Their IDs are fixed. Home Assistant recreates them on the next publication after a Core restart. Check `observed_at` when freshness matters: if the app host loses power, the last published value can linger. A clean stop marks the problem sensor unavailable.

A confirmed issue stays active until enough comparable checks clear it or the job ends. Unknown telemetry, a dark image, or a repeated JPEG interrupts confirmation and marks the problem sensor unavailable. Geometry coverage is reported separately for each object. Camera-only monitoring can report clear frames while the model comparison is unavailable.

## Review and export

Open **Recent incidents** to view the annotated evidence, mark **Real issue** or **False alarm**, or **Export JSON**. The latest 20 incidents are retained. The JPEGs are stored under `/media/p1s_print_monitor/` and are available through Home Assistant's authenticated media service. Removing an incident from retention also removes its image. The app issues observations and notifications; printer control stays with the user's own automations.

Detector scores depend on the scene. The preset threshold caught four of the first ten published Obico example images in a development sanity check; those examples are illustrative, not a representative accuracy benchmark. Adjust the threshold using reviewed examples from your own printer. No custom model training data is collected outside Home Assistant.

[Application and model source](https://github.com/1c3m4n/p1s-print-monitor)
