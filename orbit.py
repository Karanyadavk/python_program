import pygame
import math

pygame.init()
width, height = 800, 600
win = pygame.display.set_mode((width, height))
pygame.display.set_caption("Elliptical Orbit Simulation")

clock = pygame.time.Clock()

center_x, center_y = width // 2, height // 2
a, b = 200, 100
angle = 0
speed = 0.02

run = True
while run:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            run = False

    win.fill((0, 0, 0))
    pygame.draw.circle(win, (255, 255, 0), (center_x, center_y), 10)
    
    x = center_x + int(a * math.cos(angle))
    y = center_y + int(b * math.sin(angle))
    
    pygame.draw.circle(win, (0, 0, 255), (x, y), 15)
    
    angle += speed
    pygame.display.update()
    clock.tick(60)

pygame.quit()

