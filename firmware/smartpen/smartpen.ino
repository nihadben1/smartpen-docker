#include <WiFi.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_MPU6050.h>

// ===== Configuration =====
// Wi-Fi and server settings live in secrets.h, which is NOT committed.
// Copy secrets.example.h to secrets.h and fill in your own values.
#include "secrets.h"

// Identify wether the user is left-handed or right-handed
const char* HAND_ID = "RightHand";

// ===== Sensor =====
Adafruit_MPU6050 mpu;

// ===== Networking =====
WiFiClient client;
unsigned long lastReconnectAttempt = 0;
unsigned long lastSampleMs = 0;
const unsigned long RECONNECT_INTERVAL = 5000; // milliseconds
const unsigned long SAMPLE_INTERVAL_MS = 50;   // ~20 Hz

// ---- Wi-Fi connection ----
void connectToWiFi() {
	if (WiFi.status() == WL_CONNECTED) return;

	Serial.print("Connecting to WiFi...");
	WiFi.begin(ssid, password);
	unsigned long start = millis();

	while (WiFi.status() != WL_CONNECTED && millis() - start < 10000) {
		delay(500);
		Serial.print(".");
	}

	if (WiFi.status() == WL_CONNECTED) {
		Serial.println("\nConnected to WiFi");
		Serial.print("IP: ");
		Serial.println(WiFi.localIP());
	} else {
		Serial.println("\nFailed to connect to WiFi");
	}
}

// ---- TCP server connection ----
bool connectToServer() {
	if (client.connected()) return true;

	Serial.print("Connecting to server...");
	client.setTimeout(200);
	client.setNoDelay(true);

	if (client.connect(host, port)) {
		Serial.println("Connected!");
		client.print(HAND_ID);
		client.print("\n"); // identify once
		return true;
	}

	Serial.println("Failed!");
	return false;
}

void setup() {
	Serial.begin(115200);
	while (!Serial) {
		delay(10);
	}

	// Avoid Wi-Fi modem sleep latency/stalls while streaming.
	WiFi.setSleep(false);

	// Wi-Fi first
	connectToWiFi();

	// I2C bus
	Wire.begin(21, 22); // SDA, SCL pins on ESP32
	Wire.setClock(400000); // I2C fast mode

	// MPU6050 init
	if (!mpu.begin()) {
		Serial.println("Failed to initialize MPU6050!");
		while (1) {
			delay(10);
		}
	}

	// Configure sensor ranges and filter
	mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
	mpu.setGyroRange(MPU6050_RANGE_500_DEG);
	mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

	Serial.println("MPU6050 initialized.");
}

void loop() {
	// Maintain Wi-Fi connection.
	if (WiFi.status() != WL_CONNECTED) {
		connectToWiFi();
	}

	// Maintain TCP connection.
	if (!client.connected()) {
		unsigned long now = millis();
		if (now - lastReconnectAttempt > RECONNECT_INTERVAL) {
			lastReconnectAttempt = now;
			connectToServer();
		}
		delay(50);
		return;
	}

	unsigned long now = millis();
	if (now - lastSampleMs < SAMPLE_INTERVAL_MS) {
		delay(1);
		return;
	}
	lastSampleMs = now;

	// Read accelerometer and gyroscope (temperature ignored)
	sensors_event_t a, g, tempPlaceholder;
	mpu.getEvent(&a, &g, &tempPlaceholder);

	// Build CSV without dynamic String allocations (more stable over long runs).
	char payload[160];
	int written = snprintf(
		payload,
		sizeof(payload),
		"%s,%lu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
		HAND_ID,
		now,
		a.acceleration.x,
		a.acceleration.y,
		a.acceleration.z,
		g.gyro.x,
		g.gyro.y,
		g.gyro.z
	);

	if (written <= 0 || written >= (int)sizeof(payload)) {
		Serial.println("Payload formatting error");
		return;
	}

	size_t sent = client.write((const uint8_t*)payload, (size_t)written);
	if (sent != (size_t)written) {
		Serial.println("TCP write failed, reconnecting...");
		client.stop();
		return;
	}

	Serial.print(payload);
}