"""Benchmark dataset: 100 high-school level mathematics word problems.

Categories:
    #1-20   percentages, discounts, money
    #21-35  speed / distance / time
    #36-50  geometry
    #51-65  algebra and equations
    #66-75  averages
    #76-85  ratios and proportions
    #86-95  work, mixture, age
    #96-100 exponents, roots, probability, number theory

All questions are self-contained single-sentence or short-paragraph word
problems typical of high-school mathematics, written in plain English.
"""

QUESTIONS = [
    # --- percentages, discounts, money -----------------------------------
    "An instrument store gives a 10% discount to all students off the original cost of an instrument. During a back to school sale an additional 15% is taken off the discounted price. Julie, a student at the local high school, purchases a flute for $306. How much did it originally cost?",
    "A jacket is marked up 40% from its wholesale price and then put on sale at 25% off. If it sells for $63, what was the wholesale price?",
    "Lisa invests $2000 in a savings account that pays 5% annual simple interest. How much total money will she have after 3 years?",
    "A store's sales increased from 800 units to 1000 units. What was the percentage increase?",
    "After a 15% discount, a bicycle costs $340. What was its original price?",
    "A class of 30 students has 40% girls. How many boys are in the class?",
    "A solution is 25% salt. If there are 50 grams of salt, what is the total weight of the solution?",
    "The price of a shirt increased by 20% and then decreased by 20%. Is the final price higher, lower, or equal to the original price?",
    "A merchant buys apples at 3 for $1 and sells them at 5 for $3. What is his profit percentage?",
    "A car depreciates 15% per year. If it is worth $14450 after 2 years, what was its original value?",
    "John's salary was increased by 10% and then by another 10%. What is the total percentage increase?",
    "A television costs $480 before an 8% sales tax. What is the total cost including tax?",
    "A recipe serves 6 people and requires 2 cups of flour. How many cups are needed to serve 15 people?",
    "In a school of 1200 students, 55% take a foreign language. How many students do not take a foreign language?",
    "A coat is on sale at 30% off the regular price of $90. What is the sale price?",
    "A bank offers 4% annual interest compounded yearly. If $500 is deposited, what is the balance after 2 years?",
    "A baseball player's batting average rose from 0.280 to 0.320. What was the percentage increase?",
    "If a $120 item is discounted by $36, what is the discount percentage?",
    "A store makes a 25% profit by selling an item for $75. What did the store pay for the item?",
    "During a sale, all items are 15% off. If a customer pays $51 for a lamp, what was the original price?",
    # --- speed / distance / time -----------------------------------------
    "A car travels at an average speed of 60 miles per hour for 3 hours. How far does it travel?",
    "A train leaves a station at 3:15 pm and arrives at 5:45 pm, covering 150 miles. What was its average speed?",
    "A cyclist travels 48 miles in 3 hours. What is the average speed in miles per hour?",
    "Two trains start from stations 300 miles apart and travel toward each other at 50 miles per hour and 70 miles per hour. How long until they meet?",
    "A plane flies at 500 miles per hour for 2.5 hours. How far does it travel?",
    "A runner completes a marathon of 26.2 miles in 4 hours. What is the average speed?",
    "A boat travels downstream at 12 miles per hour and upstream at 8 miles per hour. What is the speed of the boat in still water?",
    "A car going 45 miles per hour takes 20 minutes to reach a town. How far away is the town?",
    "A bus travels 180 miles at 60 miles per hour. How long does the trip take?",
    "A person walks at 3 miles per hour for 2 hours and then runs at 6 miles per hour for 1 hour. What is the total distance?",
    "A train 200 meters long passes a telegraph pole in 10 seconds. What is its speed in meters per second?",
    "Two cars leave the same point at the same time in opposite directions at 40 miles per hour and 60 miles per hour. How far apart are they after 2 hours?",
    "A helicopter flies 350 miles at a speed of 175 miles per hour. How long is the flight?",
    "A snail moves at 0.1 meters per minute. How far does it travel in 2 hours?",
    "A delivery van averages 45 miles per hour and has a 270-mile route. If it leaves at 9 am, when does it arrive?",
    # --- geometry ----------------------------------------------------------
    "The perimeter of a rectangle is 24 feet and its area is 35 square feet. Find the length and width of the rectangle.",
    "A circle has a radius of 7 inches. What is its circumference? Use 3.14 for pi.",
    "The area of a triangle is 30 square centimeters and its base is 10 centimeters. What is its height?",
    "A rectangular garden is 12 meters long and 8 meters wide. What is its area?",
    "The volume of a cube is 216 cubic inches. What is the length of one edge?",
    "A cylinder has a radius of 3 centimeters and a height of 10 centimeters. What is its volume? Use 3.14 for pi.",
    "Two angles of a triangle measure 50 degrees and 60 degrees. What is the third angle?",
    "A square has a perimeter of 48 meters. What is its area?",
    "The circumference of a circle is 44 centimeters. What is its diameter? Use 3.14 for pi.",
    "A trapezoid has bases of 8 centimeters and 12 centimeters and a height of 5 centimeters. What is its area?",
    "The diagonal of a rectangle is 13 centimeters and one side is 5 centimeters. What is the other side?",
    "A sphere has a radius of 3 centimeters. What is its volume? Use 3.14 for pi.",
    "The sum of the interior angles of a polygon is 1080 degrees. How many sides does the polygon have?",
    "A parallelogram has a base of 9 meters and a height of 6 meters. What is its area?",
    "Find the length of the hypotenuse of a right triangle whose legs measure 6 and 8.",
    # --- algebra and equations --------------------------------------------
    "If x is 5 and y is 3, what is the value of 2x + 3y?",
    "Solve for x: 3x + 7 = 22.",
    "The sum of three consecutive integers is 72. What are the integers?",
    "A number increased by 25% is 60. What is the number?",
    "Twice a number decreased by 5 is 13. What is the number?",
    "Solve for x: x over 2 plus 4 equals 10.",
    "The product of a number and 7 is 63. What is the number?",
    "Solve for x: 2 times (x - 3) equals 16.",
    "If 4 more than three times a number is 25, what is the number?",
    "Solve for x: 5x - 2x + 7 = 31.",
    "The difference between a number and its square is 20. Find the number.",
    "Solve for x: x squared equals 81.",
    "If 2x + 5y = 23 and y = 3, find the value of x.",
    "Solve for x: (3x - 4) divided by 2 equals 10.",
    "A number is 5 less than twice another number. The sum of the two numbers is 25. Find the numbers.",
    # --- averages -----------------------------------------------------------
    "The average of 4 numbers is 9. What is their sum?",
    "A student's test scores are 85, 92, 78, and 89. What is the average?",
    "The average of five numbers is 12. If four of them are 10, 14, 12, and 11, what is the fifth number?",
    "The mean of 6 numbers is 15. If the number 20 is removed, what is the new mean?",
    "A class average on a test was 82. If there were 25 students, what was the total of all the test scores?",
    "The average weight of 5 people is 60 kilograms. If a sixth person weighing 72 kilograms joins them, what is the new average?",
    "A driver traveled at 50 miles per hour for the first 2 hours and 70 miles per hour for the next 3 hours. What is the average speed for the whole trip?",
    "The average of x and 14 is 11. What is the value of x?",
    "In four games a bowler scored 80, 95, 88, and 89. What must he score in the fifth game to have an average of 90?",
    "The median of the set 3, 7, 9, 12, and x is 9. What range of values could x take?",
    # --- ratios and proportions --------------------------------------------
    "Divide 60 in the ratio 2:3.",
    "A recipe requires flour and sugar in the ratio 3:2. If 6 cups of flour are used, how much sugar is needed?",
    "The ratio of boys to girls in a class is 4:5. If there are 18 girls, how many boys are in the class?",
    "If 6 workers can build a wall in 10 days, how many days will 15 workers take?",
    "A map has a scale of 1:100000. Two towns are 8 centimeters apart on the map. What is the actual distance between them?",
    "Three numbers are in the ratio 1:2:3 and their sum is 48. What are the three numbers?",
    "If 5 pens cost $7, how much do 8 pens cost?",
    "The ratio of a rectangle's length to its width is 5:3. If the width is 9 centimeters, what is the length?",
    "A car travels 150 kilometers on 12 liters of fuel. How far can it travel on 20 liters of fuel?",
    "The ratio of adults to children at a show was 2:7. If 49 children attended, how many adults were there?",
    # --- work, mixture, age --------------------------------------------------
    "A pipe can fill a tank in 6 hours and another pipe can drain it in 9 hours. If both pipes are open, how long does it take to fill the tank?",
    "Mary is twice as old as John. In 5 years, their ages will sum to 55. How old is John now?",
    "A tank contains 30 liters of a 20% salt solution. How much pure water must be added to make the solution 15% salt?",
    "One painter can paint a room in 6 hours and another painter can paint it in 4 hours. Working together, how long will it take them?",
    "A train leaves a station at 60 miles per hour. One hour later a second train leaves at 80 miles per hour on the same track. How long until the second train catches the first?",
    "A 12-liter mixture is 30% alcohol. How many liters of pure alcohol must be added to make the mixture 40% alcohol?",
    "The sum of the ages of a father and his son is 50. The father is 4 times as old as the son. How old is the son?",
    "Two pumps together can fill a pool in 3 hours. One pump alone takes 5 hours. How long does the other pump take alone?",
    "A merchant mixes 5 kilograms of $8 per kilogram coffee with 3 kilograms of $12 per kilogram coffee. What is the price per kilogram of the mixture?",
    "Five years ago, Adam was twice as old as Eve. Today Adam is 30 years old. How old is Eve?",
    # --- exponents, roots, probability, number theory ------------------------
    "Simplify 3 squared times 3 to the fourth power.",
    "What is the square root of 144?",
    "A fair coin is tossed 3 times. What is the probability of getting exactly 2 heads?",
    "What is the least common multiple of 12 and 18?",
    "Simplify 2 cubed raised to the power of 2.",
]

assert len(QUESTIONS) == 100, (
    f"benchmark must contain 100 questions, got {len(QUESTIONS)}"
)
