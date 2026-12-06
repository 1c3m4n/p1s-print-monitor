# P1S Print Monitor

A Home Assistant app that watches a Bambu P1S camera during prints. A local Obico detector looks for spaghetti. With camera calibration, a second check compares individual parts against the completed layers of the active sliced job.

[Add this repository to Home Assistant](https://my.home-assistant.io/redirect/supervisor_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2F1c3m4n%2Fp1s-print-monitor)

Open **Settings → Apps → Install app** (called **Add-on Store** in older versions), add this repository, then install and start **P1S Print Monitor**. The first install builds the image and fetches approximately 202 MB of checksum-verified model weights. Enable **Start on boot**. Open the app’s web UI to see the last assessed frame and recent incidents.

Requires Home Assistant OS with Supervisor, the Bambu Lab integration, and a working chamber camera. Supported host architectures are amd64 and aarch64. The app reads Home Assistant's existing printer connection. Inference runs on CPU and camera frames stay local.

## Automations

[Import the alert automation blueprint](https://my.home-assistant.io/redirect/blueprint_import/?blueprint_url=https%3A%2F%2Fgithub.com%2F1c3m4n%2Fp1s-print-monitor%2Fblob%2Fmain%2Fblueprints%2Fautomation%2Fp1s_problem.yaml). Create an automation from it to get persistent notifications, or customize its actions for your phone.

Trigger on the **p1s_print_monitor_alert** event to receive one notification for each newly confirmed issue. The event includes a readable reason, job, layer, object IDs, detector score, observation time, incident ID and an annotated JPEG path for the Companion app. The monitor also publishes **binary_sensor.p1s_print_monitor_problem** and **sensor.p1s_print_monitor_status**. Start with the persistent notification example in the guide, then select your own notification service.

[Configuration, calibration, automation YAML and troubleshooting](p1s_monitor/DOCS.md)

## Source and model

Application source is distributed under AGPL-3.0. The Dockerfile fetches the unmodified Obico ONNX model from its tagged release and verifies its SHA-256 digest. The test workflow builds the install image on both CPU architectures, runs the test suite, checks a real detector example, and starts the ingress panel.

[Obico model source and license](https://github.com/TheSpaghettiDetective/obico-server/tree/c68bc725ecba550ff3e0540767a38fbcf26224d9/ml_api) · [Bambu Lab integration](https://github.com/greghesp/ha-bambulab) · [License](LICENSE)
