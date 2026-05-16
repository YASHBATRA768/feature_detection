import socket

# Define server address and port
IP = "0.0.0.0"  # Listen on all available network interfaces
PORT = 5005

# Create a UDP socket (SOCK_DGRAM specifies UDP)
server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Bind the socket to the port
server_socket.bind((IP, PORT))
print(f"UDP Server listening on {IP}:{PORT}")

while True:
    # Receive data (buffer size is 1024 bytes)
    data, address = server_socket.recvfrom(1024)
    print(f"Received message: {data.decode()} from {address}")
    
    # Optional: Send a response back to the client
    response = input(str)
    server_socket.sendto(response, address)
    